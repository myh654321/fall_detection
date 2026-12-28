from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from ere_client import (
    AsyncEreAlarmWorker,
    EreAlarmClient,
    EreConfig,
    load_ere_config,
)
from fall_detector import (
    FallConfig,
    FallDetector,
    FallEvent,
    FallState,
    SKELETON_EDGES,
    TrackStatus,
)
from vlm_verifier import (
    AsyncVLMWorker,
    OllamaVLMVerifier,
    VLMVerdict,
    build_grid_image,
    ensure_ollama_running,
)

STATE_COLORS: dict[FallState, tuple[int, int, int]] = {
    FallState.NORMAL: (60, 200, 60),
    FallState.SUSPECTED: (0, 165, 255),
    FallState.FALLEN: (0, 0, 255),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO26-Pose + ByteTrack Fall Detection (Route 2)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g. 0), video file path, or RTSP URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26s-pose.pt",
        help="Ultralytics pose model path or weight name",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: auto, cpu, 0, etc.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence")
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        help="Tracker config (e.g. bytetrack.yaml, botsort.yaml)",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=10.0,
        help="Target processing FPS (0 disables frame skipping)",
    )
    parser.add_argument(
        "--confirm-sec",
        type=float,
        default=3.0,
        help="Seconds a person must stay down after a drop to confirm fall",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default="",
        help="Optional path to save annotated output video",
    )
    parser.add_argument(
        "--alerts-dir",
        type=str,
        default="runs/alerts",
        help="Directory to save fall alert snapshots, strips, and JSON metadata",
    )
    parser.add_argument(
        "--roi",
        type=str,
        default="",
        help="Optional ROI polygon coordinates: x1,y1,x2,y2,x3,y3,...",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Disable OpenCV GUI window (useful for headless runs)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after processing N frames (0 = unlimited)",
    )
    parser.add_argument(
        "--no-vlm",
        action="store_true",
        help="Disable local VLM verification (pure Route 2 rule-based mode)",
    )
    parser.add_argument(
        "--vlm-url",
        type=str,
        default="http://127.0.0.1:11434",
        help="Ollama server base URL",
    )
    parser.add_argument(
        "--vlm-model",
        type=str,
        default="qwen3-vl:4b-instruct",
        help="Ollama vision model name",
    )
    parser.add_argument(
        "--vlm-conf",
        type=float,
        default=0.5,
        help="Minimum VLM confidence required to confirm a fall alert",
    )
    parser.add_argument(
        "--suspect-sec",
        type=float,
        default=0.0,
        help="If >0, send 6-frame grid to VLM early in SUSPECTED state (default 0 = wait for confirm/vanish)",
    )
    parser.add_argument(
        "--vanish-sec",
        type=float,
        default=2.5,
        help="Seconds a dropped target stays vanished behind occlusion before triggering VANISHED (0 disables)",
    )
    parser.add_argument(
        "--ere-config",
        type=str,
        default="",
        help="Optional ERE alarm push config JSON path (e.g. ere_config.json)",
    )
    parser.add_argument(
        "--ere-url",
        type=str,
        default="",
        help="Optional override for ERE alarm webhook_url",
    )
    parser.add_argument(
        "--ere-app-id",
        type=str,
        default="",
        help="Optional override for ERE app_id",
    )
    parser.add_argument(
        "--ere-app-secret",
        type=str,
        default="",
        help="Optional override for ERE app_secret",
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default="",
        help="Optional override for ERE camera_id",
    )
    parser.add_argument(
        "--location-desc",
        type=str,
        default="",
        help="Optional override for ERE location_desc",
    )
    parser.add_argument(
        "--wgs84-lat",
        type=float,
        default=None,
        help="Optional override for ERE wgs84_lat",
    )
    parser.add_argument(
        "--wgs84-lng",
        type=float,
        default=None,
        help="Optional override for ERE wgs84_lng",
    )
    parser.add_argument(
        "--ere-cooldown",
        type=float,
        default=None,
        help="Optional override for ERE client-side cooldown_seconds",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg.lower() != "auto":
        return device_arg
    return "0" if torch.cuda.is_available() else "cpu"


def parse_roi(roi_str: str) -> np.ndarray | None:
    if not roi_str.strip():
        return None
    parts = [p.strip() for p in roi_str.split(",") if p.strip()]
    if len(parts) < 6 or len(parts) % 2 != 0:
        raise ValueError(
            "--roi must contain at least 3 x,y pairs (e.g. '100,100,500,100,500,400,100,400')"
        )
    coords = [int(float(v)) for v in parts]
    return np.array(coords, dtype=np.int32).reshape(-1, 2)


def is_live_source(source: str) -> bool:
    if source.isdigit():
        return True
    lower = source.lower()
    return lower.startswith(("rtsp://", "rtmp://", "http://", "https://"))


def open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        cam_idx = int(source)
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        cap = cv2.VideoCapture(cam_idx)
        return cap
    return cv2.VideoCapture(source)


def extract_detections(result, kp_conf_thresh: float) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0 or boxes.id is None:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    track_ids = boxes.id.int().cpu().tolist()

    kps_xy = None
    kps_conf = None
    if result.keypoints is not None:
        if result.keypoints.xy is not None:
            kps_xy = result.keypoints.xy.cpu().numpy()
        if result.keypoints.conf is not None:
            kps_conf = result.keypoints.conf.cpu().numpy()

    detections: list[dict] = []
    for i, tid in enumerate(track_ids):
        det = {
            "track_id": int(tid),
            "bbox": xyxy[i].tolist(),
            "keypoints": kps_xy[i] if kps_xy is not None and i < len(kps_xy) else None,
            "keypoint_confs": (
                kps_conf[i] if kps_conf is not None and i < len(kps_conf) else None
            ),
        }
        detections.append(det)
    return detections


def draw_skeleton(
    canvas: np.ndarray,
    kps: np.ndarray | None,
    confs: np.ndarray | None,
    color: tuple[int, int, int],
    conf_thresh: float,
) -> None:
    if kps is None:
        return
    num_kps = len(kps)
    for i in range(num_kps):
        x, y = float(kps[i, 0]), float(kps[i, 1])
        c = float(confs[i]) if confs is not None and i < len(confs) else 1.0
        if (x > 0 or y > 0) and c >= conf_thresh:
            cv2.circle(canvas, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)

    for a, b in SKELETON_EDGES:
        if a >= num_kps or b >= num_kps:
            continue
        xa, ya = float(kps[a, 0]), float(kps[a, 1])
        xb, yb = float(kps[b, 0]), float(kps[b, 1])
        ca = float(confs[a]) if confs is not None and a < len(confs) else 1.0
        cb = float(confs[b]) if confs is not None and b < len(confs) else 1.0
        if (xa > 0 or ya > 0) and (xb > 0 or yb > 0) and ca >= conf_thresh and cb >= conf_thresh:
            cv2.line(
                canvas,
                (int(xa), int(ya)),
                (int(xb), int(yb)),
                color,
                2,
                cv2.LINE_AA,
            )


def draw_hud(
    frame: np.ndarray,
    statuses: dict[int, TrackStatus],
    roi_polygon: np.ndarray | None,
    proc_fps: float,
    device_label: str,
    alert_count: int,
    kp_conf_thresh: float,
    vlm_status_text: str = "",
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    if roi_polygon is not None and len(roi_polygon) >= 3:
        cv2.polylines(canvas, [roi_polygon], True, (255, 220, 0), 2, cv2.LINE_AA)

    any_fallen = False
    for tid, st in statuses.items():
        color = STATE_COLORS[st.state]
        if st.state == FallState.FALLEN:
            any_fallen = True

        x1, y1, x2, y2 = [int(round(v)) for v in st.bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        draw_skeleton(canvas, st.keypoints, st.keypoint_confs, color, kp_conf_thresh)

        ang = st.metrics.torso_angle
        ang_str = f"{ang:.0f}" if ang is not None else "NA"
        label = f"ID:{tid} {st.state.value} ang:{ang_str} dwell:{st.dwell_seconds:.1f}s"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(canvas, (0, 0), (w, 38), (24, 24, 24), -1)
    bar_text = (
        f"FPS:{proc_fps:.1f} | Device:{device_label} | "
        f"Persons:{len(statuses)} | Alerts:{alert_count}"
    )
    if vlm_status_text:
        bar_text = f"{bar_text} | {vlm_status_text}"
    cv2.putText(
        canvas,
        bar_text,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    if any_fallen:
        banner = "FALL ALERT!"
        (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        bx = max(10, (w - bw) // 2)
        cv2.rectangle(canvas, (bx - 16, 46), (bx + bw + 16, 46 + bh + 20), (0, 0, 220), -1)
        cv2.putText(
            canvas,
            banner,
            (bx, 46 + bh + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )

    return canvas


def save_alert_artifacts(
    alerts_dir: Path,
    event: FallEvent,
    annotated_frame: np.ndarray | None,
    grid_image: np.ndarray | None = None,
    verdict: VLMVerdict | None = None,
) -> Path:
    alerts_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    stem = f"fall_id{event.track_id}_{stamp}"

    snap_path: Path | None = None
    if annotated_frame is not None:
        snap_path = alerts_dir / f"{stem}_alert.jpg"
        cv2.imwrite(str(snap_path), annotated_frame)

    grid = grid_image if grid_image is not None else build_grid_image(event.key_frames)
    grid_path: Path | None = None
    if grid is not None:
        grid_path = alerts_dir / f"{stem}_grid.jpg"
        cv2.imwrite(str(grid_path), grid)

    meta: dict = {
        "track_id": event.track_id,
        "trigger_state": event.trigger_state.value,
        "video_or_stream_ts": round(event.timestamp, 3),
        "bbox": [round(v, 2) for v in event.bbox],
        "dwell_seconds": round(event.dwell_seconds, 3),
        "triggered_by_drop": event.triggered_by_drop,
        "torso_angle": (
            round(event.torso_angle, 2) if event.torso_angle is not None else None
        ),
        "drop_speed": round(event.drop_speed, 3),
        "verifier_reason": event.verifier_reason,
        "alert_image": str(snap_path) if snap_path is not None else None,
        "grid_image": str(grid_path) if grid_path is not None else None,
    }
    if verdict is not None:
        meta["vlm_verdict"] = {
            "is_person": verdict.is_person,
            "is_fall": verdict.is_fall,
            "severity": verdict.severity,
            "confidence": round(verdict.confidence, 3),
            "reason": verdict.reason,
            "latency_sec": round(verdict.latency_sec, 2),
        }
    json_path = alerts_dir / f"{stem}.json"
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return json_path


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    device_label = "CUDA" if device != "cpu" else "CPU"
    roi_polygon = parse_roi(args.roi)

    vlm_enabled = not args.no_vlm
    ollama_proc = None
    vlm_worker: AsyncVLMWorker | None = None
    if vlm_enabled:
        root_dir = Path(__file__).resolve().parent
        print(f"[INFO] Initializing local VLM ({args.vlm_model} @ {args.vlm_url}) ...")
        ollama_proc = ensure_ollama_running(
            root_dir / "ollama",
            root_dir / "models" / "ollama",
            base_url=args.vlm_url,
        )
        vlm_worker = AsyncVLMWorker(
            OllamaVLMVerifier(base_url=args.vlm_url, model=args.vlm_model)
        )

    ere_worker: AsyncEreAlarmWorker | None = None
    if args.ere_config or args.ere_url:
        ere_cfg = load_ere_config(args.ere_config) if args.ere_config else EreConfig()
        if args.ere_url:
            ere_cfg.webhook_url = args.ere_url
        if args.ere_app_id:
            ere_cfg.app_id = args.ere_app_id
        if args.ere_app_secret:
            ere_cfg.app_secret = args.ere_app_secret
        if args.camera_id:
            ere_cfg.camera_id = args.camera_id
        if args.location_desc:
            ere_cfg.location_desc = args.location_desc
        if args.wgs84_lat is not None:
            ere_cfg.wgs84_lat = args.wgs84_lat
        if args.wgs84_lng is not None:
            ere_cfg.wgs84_lng = args.wgs84_lng
        if args.ere_cooldown is not None:
            ere_cfg.cooldown_seconds = args.ere_cooldown
        if ere_cfg.enabled and ere_cfg.webhook_url:
            ere_worker = AsyncEreAlarmWorker(EreAlarmClient(ere_cfg))
            print(
                f"[INFO] ERE alarm push enabled: url={ere_cfg.webhook_url} "
                f"camera_id={ere_cfg.camera_id} location={ere_cfg.location_desc} "
                f"cooldown={ere_cfg.cooldown_seconds:.0f}s"
            )
        else:
            print("[INFO] ERE alarm push disabled by config")

    print(
        f"[INFO] Loading model={args.model} device={device} ({device_label}) "
        f"tracker={args.tracker} target_fps={args.target_fps} vlm={vlm_enabled}"
    )
    model = YOLO(args.model)

    cfg = FallConfig(
        confirm_seconds=args.confirm_sec,
        suspect_emit_seconds=max(0.1, args.suspect_sec),
        emit_on_suspected=(vlm_enabled and args.suspect_sec > 0),
        enable_vanish_detection=(args.vanish_sec > 0),
        vanish_confirm_seconds=args.vanish_sec if args.vanish_sec > 0 else 2.5,
    )
    detector = FallDetector(config=cfg)

    cap = open_capture(args.source)
    if not cap.isOpened():
        print(
            f"[ERROR] Failed to open source '{args.source}'.\n"
            "Troubleshooting tips:\n"
            "  1. If using a webcam (source=0), check Windows Settings -> Privacy -> Camera, "
            "or physical camera shutter, or try --source 1.\n"
            "  2. If using a video file, verify the file path exists.\n"
            "  3. If using RTSP, check network reachability and stream credentials."
        )
        return 1

    live = is_live_source(args.source)
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    video_fps = raw_fps if raw_fps and 1.0 <= raw_fps <= 240.0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    writer: cv2.VideoWriter | None = None
    if args.save_video:
        out_path = Path(args.save_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fps = (
            args.target_fps
            if (args.target_fps > 0 and not live and args.target_fps < video_fps)
            else video_fps
        )
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (width, height))
        if not writer.isOpened():
            print(f"[WARN] Could not open VideoWriter for {out_path}")
            writer = None

    alerts_dir = Path(args.alerts_dir)
    alert_count = 0
    frame_idx = 0
    processed_count = 0
    next_sample_ts = 0.0
    last_live_infer_ts = -1e9
    paused = False
    ema_fps = 0.0
    last_statuses: dict[int, TrackStatus] = {}

    stats_lock = threading.Lock()
    vlm_stats = {"confirmed": 0, "minor": 0, "rejected": 0}
    pending_rejections: list[tuple[int, float]] = []

    def _get_vlm_hud_text() -> str:
        if vlm_worker is None:
            return "VLM:OFF"
        with stats_lock:
            return (
                f"VLM:ON(p:{vlm_worker.pending_count}/"
                f"emg:{vlm_stats['confirmed']}/min:{vlm_stats['minor']}/rej:{vlm_stats['rejected']})"
            )

    try:
        while True:
            if paused and not args.no_show:
                key = cv2.waitKey(50) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    paused = False
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            ts = time.monotonic() if live else (frame_idx / video_fps)
            frame_idx += 1

            should_process = True
            if args.target_fps > 0:
                if live:
                    if (ts - last_live_infer_ts) < (1.0 / args.target_fps):
                        should_process = False
                else:
                    if ts + 1e-6 < next_sample_ts:
                        should_process = False
                    else:
                        while next_sample_ts <= ts + 1e-6:
                            next_sample_ts += 1.0 / args.target_fps

            if should_process:
                t0 = time.perf_counter()
                if live:
                    last_live_infer_ts = ts

                if vlm_worker is not None:
                    with stats_lock:
                        rej_batch = list(pending_rejections)
                        pending_rejections.clear()
                    for rej_tid, rej_ts in rej_batch:
                        detector.mark_rejected(rej_tid, rej_ts)

                results = model.track(
                    frame,
                    persist=True,
                    tracker=args.tracker,
                    conf=args.conf,
                    imgsz=args.imgsz,
                    device=device,
                    verbose=False,
                )
                detections = extract_detections(results[0], cfg.kp_conf_thresh)
                last_statuses, events = detector.update(
                    ts, detections, frame=frame, roi_polygon=roi_polygon
                )

                dt_infer = max(1e-4, time.perf_counter() - t0)
                inst_fps = 1.0 / dt_infer
                ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)
                processed_count += 1

                annotated = draw_hud(
                    frame,
                    last_statuses,
                    roi_polygon,
                    ema_fps,
                    device_label,
                    alert_count,
                    cfg.kp_conf_thresh,
                    vlm_status_text=_get_vlm_hud_text(),
                )

                for ev in events:
                    grid = build_grid_image(ev.key_frames, max_frames=cfg.event_frame_count)
                    if vlm_worker is None:
                        alert_count += 1
                        meta_path = save_alert_artifacts(
                            alerts_dir, ev, annotated, grid_image=grid
                        )
                        print(
                            f"[ALERT] Fall confirmed! track_id={ev.track_id} "
                            f"ts={ev.timestamp:.2f}s dwell={ev.dwell_seconds:.2f}s "
                            f"drop={ev.triggered_by_drop} saved={meta_path}"
                        )
                        if ere_worker is not None:
                            grid_path = meta_path.with_name(f"{meta_path.stem}_grid.jpg")
                            ere_worker.submit(
                                vlm_reason=f"规则检测确认跌倒({ev.trigger_state.value})",
                                confidence=1.0,
                                occurred_at=int(time.time()),
                                image_path=grid_path if grid_path.exists() else None,
                                grid_image=grid,
                            )
                    elif grid is not None:
                        frame_snap = annotated.copy()
                        hint = (
                            f"触发阶段:{ev.trigger_state.value}, "
                            f"躯干倾角:{ev.torso_angle or 0:.0f}度, 停留:{ev.dwell_seconds:.1f}秒"
                        )

                        def _on_vlm_result(
                            payload: tuple[FallEvent, np.ndarray, np.ndarray],
                            verdict: VLMVerdict,
                        ) -> None:
                            nonlocal alert_count
                            p_ev, p_frame, p_grid = payload
                            is_emergency = (
                                verdict.is_person
                                and verdict.severity == "emergency"
                                and verdict.confidence >= args.vlm_conf
                            )
                            is_minor = (
                                verdict.is_person
                                and verdict.severity == "minor"
                            )
                            if is_emergency:
                                meta_path = save_alert_artifacts(
                                    alerts_dir / "confirmed",
                                    p_ev,
                                    p_frame,
                                    grid_image=p_grid,
                                    verdict=verdict,
                                )
                                with stats_lock:
                                    alert_count += 1
                                    vlm_stats["confirmed"] += 1
                                print(
                                    f"[VLM EMERGENCY] id={p_ev.track_id} "
                                    f"stage={p_ev.trigger_state.value} ts={p_ev.timestamp:.2f}s "
                                    f"conf={verdict.confidence:.2f} ({verdict.latency_sec:.2f}s) "
                                    f"reason={verdict.reason} saved={meta_path}"
                                )
                                if ere_worker is not None:
                                    grid_path = meta_path.with_name(f"{meta_path.stem}_grid.jpg")
                                    ere_worker.submit(
                                        vlm_reason=verdict.reason,
                                        confidence=verdict.confidence,
                                        occurred_at=int(time.time()),
                                        image_path=grid_path if grid_path.exists() else None,
                                        grid_image=p_grid,
                                    )
                            elif is_minor:
                                meta_path = save_alert_artifacts(
                                    alerts_dir / "minor",
                                    p_ev,
                                    None,
                                    grid_image=p_grid,
                                    verdict=verdict,
                                )
                                with stats_lock:
                                    vlm_stats["minor"] += 1
                                    pending_rejections.append((p_ev.track_id, p_ev.timestamp))
                                print(
                                    f"[VLM MINOR] id={p_ev.track_id} "
                                    f"stage={p_ev.trigger_state.value} ts={p_ev.timestamp:.2f}s "
                                    f"conf={verdict.confidence:.2f} ({verdict.latency_sec:.2f}s) "
                                    f"reason={verdict.reason} saved={meta_path}"
                                )
                            else:
                                meta_path = save_alert_artifacts(
                                    alerts_dir / "rejected",
                                    p_ev,
                                    None,
                                    grid_image=p_grid,
                                    verdict=verdict,
                                )
                                with stats_lock:
                                    vlm_stats["rejected"] += 1
                                    pending_rejections.append((p_ev.track_id, p_ev.timestamp))
                                print(
                                    f"[VLM REJECTED] id={p_ev.track_id} "
                                    f"stage={p_ev.trigger_state.value} ts={p_ev.timestamp:.2f}s "
                                    f"person={verdict.is_person} sev={verdict.severity} "
                                    f"conf={verdict.confidence:.2f} ({verdict.latency_sec:.2f}s) "
                                    f"reason={verdict.reason} saved={meta_path}"
                                )

                        submitted = vlm_worker.submit(
                            (ev, frame_snap, grid), grid, hint, _on_vlm_result
                        )
                        if submitted:
                            print(
                                f"[VLM QUEUED] id={ev.track_id} stage={ev.trigger_state.value} "
                                f"ts={ev.timestamp:.2f}s frames={len(ev.key_frames)}"
                            )

                if writer is not None:
                    writer.write(annotated)

                if not args.no_show:
                    cv2.imshow("YOLO26 Fall Detection", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("p"):
                        paused = True

                if args.max_frames > 0 and processed_count >= args.max_frames:
                    break
            else:
                if not args.no_show:
                    preview = draw_hud(
                        frame,
                        last_statuses,
                        roi_polygon,
                        ema_fps,
                        device_label,
                        alert_count,
                        cfg.kp_conf_thresh,
                        vlm_status_text=_get_vlm_hud_text(),
                    )
                    cv2.imshow("YOLO26 Fall Detection", preview)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("p"):
                        paused = True
    finally:
        if vlm_worker is not None:
            if vlm_worker.pending_count > 0:
                print(
                    f"[INFO] Waiting for {vlm_worker.pending_count} pending VLM verification(s)..."
                )
            vlm_worker.wait_all(timeout=60.0)
            vlm_worker.stop()
        if ere_worker is not None:
            if ere_worker.pending_count > 0:
                print(
                    f"[INFO] Waiting for {ere_worker.pending_count} pending ERE alarm push(es)..."
                )
            ere_worker.wait_all(timeout=15.0)
            ere_worker.stop()
        if ollama_proc is not None:
            ollama_proc.terminate()
            try:
                ollama_proc.wait(timeout=5.0)
            except Exception:
                ollama_proc.kill()
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    print(
        f"[DONE] Frames read={frame_idx}, processed={processed_count}, "
        f"alerts={alert_count}, avg_fps={ema_fps:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
