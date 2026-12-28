from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Protocol

import cv2
import numpy as np

NOSE = 0
L_SHOULDER = 5
R_SHOULDER = 6
L_HIP = 11
R_HIP = 12
L_KNEE = 13
R_KNEE = 14
L_ANKLE = 15
R_ANKLE = 16

SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


class FallState(str, Enum):
    NORMAL = "NORMAL"
    SUSPECTED = "SUSPECTED"
    FALLEN = "FALLEN"
    VANISHED = "VANISHED"


@dataclass
class FallConfig:
    kp_conf_thresh: float = 0.30
    torso_angle_thresh_deg: float = 55.0
    upright_angle_thresh_deg: float = 35.0
    aspect_ratio_thresh: float = 1.15
    head_hip_ratio_thresh: float = 0.30
    height_collapse_ratio: float = 0.65
    drop_speed_thresh: float = 0.45
    drop_disp_thresh: float = 0.25
    confirm_seconds: float = 3.0
    slow_confirm_seconds: float = 3.0
    posture_grace_seconds: float = 0.35
    recover_seconds: float = 1.0
    stillness_speed_thresh: float = 0.18
    history_seconds: float = 3.5
    global_history_seconds: float = 8.0
    global_frame_interval: float = 0.2
    track_ttl_seconds: float = 3.0
    alert_cooldown_seconds: float = 10.0
    suspect_emit_seconds: float = 0.6
    event_frame_count: int = 6
    emit_on_suspected: bool = False
    enable_vanish_detection: bool = True
    vanish_confirm_seconds: float = 2.5
    edge_margin_ratio: float = 0.05


@dataclass
class FrameMetrics:
    timestamp: float
    bbox: tuple[float, float, float, float]
    torso_angle: float | None
    aspect_ratio: float
    head_hip_ratio: float
    height_ratio: float
    upper_y: float
    hip_y: float
    center_xy: tuple[float, float]
    is_fallen_posture: bool
    is_upright_posture: bool
    drop_speed: float
    has_recent_drop: bool
    center_speed: float


@dataclass
class TrackStatus:
    track_id: int
    state: FallState
    bbox: tuple[float, float, float, float]
    keypoints: np.ndarray | None
    keypoint_confs: np.ndarray | None
    metrics: FrameMetrics
    dwell_seconds: float
    ref_height: float
    triggered_by_drop: bool


@dataclass
class FallEvent:
    track_id: int
    timestamp: float
    bbox: tuple[float, float, float, float]
    dwell_seconds: float
    triggered_by_drop: bool
    torso_angle: float | None
    drop_speed: float
    key_frames: list[tuple[str, np.ndarray]] = field(default_factory=list)
    verifier_reason: str = "rule_confirmed"
    trigger_state: FallState = FallState.FALLEN


class BaseEventVerifier(Protocol):

    def verify(self, event: FallEvent) -> tuple[bool, str]:
        ...


class NoOpVerifier:

    def verify(self, event: FallEvent) -> tuple[bool, str]:
        return True, "rule_confirmed"


@dataclass
class _PersonTrack:
    track_id: int
    history: deque[FrameMetrics] = field(default_factory=deque)
    frame_ring: deque[tuple[float, np.ndarray]] = field(default_factory=deque)
    ref_height: float = 0.0
    has_standing_ref: bool = False
    state: FallState = FallState.NORMAL
    fallen_posture_start_ts: float | None = None
    suspect_start_ts: float | None = None
    last_fallen_ts: float | None = None
    upright_start_ts: float | None = None
    triggered_by_drop: bool = False
    last_alert_ts: float | None = None
    last_vlm_submit_ts: float | None = None
    suspect_emitted: bool = False
    rejected_until_ts: float | None = None
    had_pre_vanish_anomaly: bool = False
    vanish_anomaly_ts: float | None = None
    vanish_emitted: bool = False
    last_seen_ts: float = 0.0
    pre_fall_frame: np.ndarray | None = None
    suspect_frame: np.ndarray | None = None


def _is_kp_valid(
    kps: np.ndarray | None,
    confs: np.ndarray | None,
    idx: int,
    conf_thresh: float,
) -> bool:
    if kps is None or idx >= len(kps):
        return False
    x, y = float(kps[idx, 0]), float(kps[idx, 1])
    if x <= 0.0 and y <= 0.0:
        return False
    if confs is not None and idx < len(confs):
        return float(confs[idx]) >= conf_thresh
    return True


def _mean_valid_kp(
    kps: np.ndarray | None,
    confs: np.ndarray | None,
    indices: tuple[int, ...],
    conf_thresh: float,
) -> tuple[float, float] | None:
    pts = [
        (float(kps[i, 0]), float(kps[i, 1]))
        for i in indices
        if _is_kp_valid(kps, confs, i, conf_thresh)
    ]
    if not pts:
        return None
    sx = sum(p[0] for p in pts) / len(pts)
    sy = sum(p[1] for p in pts) / len(pts)
    return sx, sy


class FallDetector:

    def __init__(
        self,
        config: FallConfig | None = None,
        verifier: BaseEventVerifier | None = None,
    ) -> None:
        self.config = config or FallConfig()
        self.verifier: BaseEventVerifier = verifier or NoOpVerifier()
        self._tracks: dict[int, _PersonTrack] = {}
        self._global_frames: deque[tuple[float, np.ndarray]] = deque()
        self._last_frame_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._tracks.clear()
        self._global_frames.clear()
        self._last_frame_shape = None

    def mark_rejected(self, track_id: int, timestamp: float) -> None:
        track = self._tracks.get(track_id)
        if track is None:
            return
        self._reset_to_normal(track)
        track.rejected_until_ts = timestamp + self.config.alert_cooldown_seconds

    def update(
        self,
        timestamp: float,
        detections: list[dict],
        frame: np.ndarray | None = None,
        roi_polygon: np.ndarray | None = None,
    ) -> tuple[dict[int, TrackStatus], list[FallEvent]]:
        statuses: dict[int, TrackStatus] = {}
        events: list[FallEvent] = []

        global_sampled = False
        shared_frame: np.ndarray | None = None
        if frame is not None:
            self._last_frame_shape = (frame.shape[0], frame.shape[1])
            if (
                not self._global_frames
                or (timestamp - self._global_frames[-1][0]) >= self.config.global_frame_interval - 1e-6
            ):
                self._global_frames.append((timestamp, frame.copy()))
                global_sampled = True
            while (
                self._global_frames
                and (timestamp - self._global_frames[0][0]) > self.config.global_history_seconds
            ):
                self._global_frames.popleft()
            if self._global_frames:
                shared_frame = self._global_frames[-1][1]

        current_ids = set()
        for det in detections:
            tid = int(det["track_id"])
            raw_bbox = det["bbox"]
            if roi_polygon is not None and len(roi_polygon) >= 3:
                foot_x = 0.5 * (float(raw_bbox[0]) + float(raw_bbox[2]))
                foot_y = float(raw_bbox[3])
                if cv2.pointPolygonTest(roi_polygon, (foot_x, foot_y), False) < 0:
                    continue
            current_ids.add(tid)

        for det in detections:
            track_id = int(det["track_id"])
            raw_bbox = det["bbox"]
            bbox = (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )

            if roi_polygon is not None and len(roi_polygon) >= 3:
                foot_x = 0.5 * (bbox[0] + bbox[2])
                foot_y = bbox[3]
                if cv2.pointPolygonTest(roi_polygon, (foot_x, foot_y), False) < 0:
                    continue

            kps_raw = det.get("keypoints")
            confs_raw = det.get("keypoint_confs")
            kps = np.asarray(kps_raw, dtype=np.float32) if kps_raw is not None else None
            confs = (
                np.asarray(confs_raw, dtype=np.float32)
                if confs_raw is not None
                else None
            )

            track = self._tracks.get(track_id)
            if track is None:
                track = self._try_handoff_track(track_id, bbox, timestamp, current_ids)
                if track is None:
                    track = _PersonTrack(track_id=track_id)
                self._tracks[track_id] = track
            track.last_seen_ts = timestamp

            if shared_frame is not None:
                if global_sampled or not track.frame_ring:
                    track.frame_ring.append((timestamp, shared_frame))
                while (
                    track.frame_ring
                    and (timestamp - track.frame_ring[0][0]) > self.config.history_seconds
                ):
                    track.frame_ring.popleft()

            metrics = self._compute_metrics(track, timestamp, bbox, kps, confs)
            track.history.append(metrics)
            while (
                track.history
                and (timestamp - track.history[0].timestamp) > self.config.history_seconds
            ):
                track.history.popleft()

            event = self._step_state_machine(track, metrics, frame)
            if event is not None:
                events.append(event)

            dwell = 0.0
            if (
                track.state in (FallState.SUSPECTED, FallState.FALLEN)
                and track.suspect_start_ts is not None
            ):
                dwell = max(0.0, timestamp - track.suspect_start_ts)

            statuses[track_id] = TrackStatus(
                track_id=track_id,
                state=track.state,
                bbox=bbox,
                keypoints=kps,
                keypoint_confs=confs,
                metrics=metrics,
                dwell_seconds=dwell,
                ref_height=track.ref_height,
                triggered_by_drop=track.triggered_by_drop,
            )

        if self.config.enable_vanish_detection:
            events.extend(
                self._check_vanished_tracks(timestamp, current_ids, statuses, frame)
            )

        self._prune_stale_tracks(timestamp)
        return statuses, events

    def _compute_metrics(
        self,
        track: _PersonTrack,
        timestamp: float,
        bbox: tuple[float, float, float, float],
        kps: np.ndarray | None,
        confs: np.ndarray | None,
    ) -> FrameMetrics:
        cfg = self.config
        x1, y1, x2, y2 = bbox
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        aspect_ratio = box_w / box_h
        center_xy = (0.5 * (x1 + x2), 0.5 * (y1 + y2))

        shoulder_mid = _mean_valid_kp(
            kps, confs, (L_SHOULDER, R_SHOULDER), cfg.kp_conf_thresh
        )
        hip_mid = _mean_valid_kp(kps, confs, (L_HIP, R_HIP), cfg.kp_conf_thresh)
        nose_pt = _mean_valid_kp(kps, confs, (NOSE,), cfg.kp_conf_thresh)
        knee_mid = _mean_valid_kp(kps, confs, (L_KNEE, R_KNEE), cfg.kp_conf_thresh)
        ankle_mid = _mean_valid_kp(kps, confs, (L_ANKLE, R_ANKLE), cfg.kp_conf_thresh)

        torso_angle: float | None = None
        if shoulder_mid is not None and hip_mid is not None:
            dx = hip_mid[0] - shoulder_mid[0]
            dy = hip_mid[1] - shoulder_mid[1]
            if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                torso_angle = math.degrees(math.atan2(abs(dx), dy))
            else:
                torso_angle = 90.0

        clearly_upright = (
            torso_angle is not None
            and torso_angle < 30.0
            and box_h > box_w * 1.1
        )
        if clearly_upright:
            if not track.has_standing_ref:
                track.ref_height = box_h
                track.has_standing_ref = True
            else:
                track.ref_height = 0.85 * track.ref_height + 0.15 * box_h
        elif track.ref_height <= 0.0:
            track.ref_height = max(box_w, box_h)

        ref_h = max(1.0, track.ref_height)

        if nose_pt is not None:
            upper_y = nose_pt[1]
        elif shoulder_mid is not None:
            upper_y = shoulder_mid[1]
        else:
            upper_y = y1 + 0.15 * box_h

        hip_y = hip_mid[1] if hip_mid is not None else (y1 + 0.55 * box_h)
        head_hip_ratio = (hip_y - upper_y) / ref_h
        height_ratio = box_h / ref_h

        if torso_angle is not None:
            is_upright = (
                torso_angle <= cfg.upright_angle_thresh_deg
                and head_hip_ratio > 0.18
            )
        else:
            is_upright = aspect_ratio < 0.85 and height_ratio >= 0.70

        is_fallen = False
        if shoulder_mid is not None and hip_mid is not None and torso_angle is not None:
            pose_collapsed = (
                head_hip_ratio <= cfg.head_hip_ratio_thresh
                or aspect_ratio >= cfg.aspect_ratio_thresh
                or height_ratio <= cfg.height_collapse_ratio
            )
            if torso_angle >= cfg.torso_angle_thresh_deg and pose_collapsed:
                is_fallen = True
                if ankle_mid is not None:
                    ankle_below_hip = (ankle_mid[1] - hip_y) / ref_h > 0.30
                    knees_ok = knee_mid is None or knee_mid[1] > hip_y
                    if (
                        ankle_below_hip
                        and knees_ok
                        and aspect_ratio < 1.10
                        and torso_angle < 75.0
                    ):
                        is_fallen = False
            elif (
                aspect_ratio >= 1.35
                and (head_hip_ratio <= 0.25 or height_ratio <= cfg.height_collapse_ratio)
            ):
                is_fallen = True
        else:
            if (
                track.has_standing_ref
                and aspect_ratio >= 1.35
                and height_ratio <= 0.55
            ):
                is_fallen = True

        drop_speed = 0.0
        has_recent_drop = False
        center_speed = 0.0

        recent_upper = [upper_y]
        recent_hip = [hip_y]
        for prev in track.history:
            dt = timestamp - prev.timestamp
            if 0.0 <= dt <= 1.2:
                recent_upper.append(prev.upper_y)
                recent_hip.append(prev.hip_y)
            if 0.15 <= dt <= 1.2:
                v_upper = (upper_y - prev.upper_y) / (dt * ref_h)
                v_hip = (hip_y - prev.hip_y) / (dt * ref_h)
                drop_speed = max(drop_speed, v_upper, v_hip)

        net_drop = max(
            (upper_y - min(recent_upper)) / ref_h,
            (hip_y - min(recent_hip)) / ref_h,
        )
        if drop_speed >= cfg.drop_speed_thresh and net_drop >= cfg.drop_disp_thresh:
            has_recent_drop = True

        motion_candidates = [
            prev for prev in track.history if 0.35 <= (timestamp - prev.timestamp) <= 1.0
        ]
        if motion_candidates:
            ref_prev = motion_candidates[0]
            dt_m = max(1e-3, timestamp - ref_prev.timestamp)
            dist = math.hypot(
                center_xy[0] - ref_prev.center_xy[0],
                center_xy[1] - ref_prev.center_xy[1],
            )
            center_speed = dist / (dt_m * ref_h)

        return FrameMetrics(
            timestamp=timestamp,
            bbox=bbox,
            torso_angle=torso_angle,
            aspect_ratio=aspect_ratio,
            head_hip_ratio=head_hip_ratio,
            height_ratio=height_ratio,
            upper_y=upper_y,
            hip_y=hip_y,
            center_xy=center_xy,
            is_fallen_posture=is_fallen,
            is_upright_posture=is_upright,
            drop_speed=drop_speed,
            has_recent_drop=has_recent_drop,
            center_speed=center_speed,
        )

    def _pick_pre_fall_frame(
        self, track: _PersonTrack, timestamp: float
    ) -> np.ndarray | None:
        if not track.frame_ring:
            return None
        target_ts = timestamp - 1.0
        best_frame = track.frame_ring[0][1]
        best_diff = abs(track.frame_ring[0][0] - target_ts)
        for ts, frm in track.frame_ring:
            diff = abs(ts - target_ts)
            if diff < best_diff:
                best_diff = diff
                best_frame = frm
        return best_frame

    def _sample_event_frames(
        self,
        track: _PersonTrack,
        timestamp: float,
        current_frame: np.ndarray | None,
        current_bbox: tuple[float, float, float, float],
    ) -> list[tuple[str, np.ndarray]]:
        count = max(1, self.config.event_frame_count)
        if self._global_frames:
            source = list(self._global_frames)
            if current_frame is not None and abs(timestamp - source[-1][0]) > 0.05:
                source.append((timestamp, current_frame))
        else:
            source = list(track.frame_ring)
            if not source and current_frame is not None:
                source = [(timestamp, current_frame)]
        if not source:
            return []

        anchor = track.suspect_start_ts if track.suspect_start_ts is not None else timestamp
        start_ts = anchor - 2.2
        window = [(t, f) for (t, f) in source if start_ts <= t <= timestamp + 1e-6]
        if len(window) < count:
            window = [(t, f) for (t, f) in source if t <= timestamp + 1e-6][-count:]
        if not window:
            return []

        if len(window) <= count:
            chosen = window
        else:
            idxs = np.linspace(0, len(window) - 1, num=count, dtype=int)
            chosen = [window[int(i)] for i in idxs]

        recent_bboxes = [
            m.bbox for m in track.history if (timestamp - m.timestamp) <= 3.5
        ] or [current_bbox]
        fh, fw = chosen[-1][1].shape[:2]
        ux1 = min(b[0] for b in recent_bboxes)
        uy1 = min(b[1] for b in recent_bboxes)
        ux2 = max(b[2] for b in recent_bboxes)
        uy2 = max(b[3] for b in recent_bboxes)
        if (ux2 - ux1) > 0.75 * fw or (uy2 - uy1) > 0.75 * fh:
            ux1, uy1, ux2, uy2 = current_bbox

        pad = max(60.0, 0.55 * max(ux2 - ux1, uy2 - uy1))
        cx1 = max(0, int(math.floor(ux1 - pad)))
        cy1 = max(0, int(math.floor(uy1 - pad)))
        cx2 = min(fw, int(math.ceil(ux2 + pad)))
        cy2 = min(fh, int(math.ceil(uy2 + pad)))

        first_hist_ts = track.history[0].timestamp if track.history else timestamp
        first_hist_bbox = track.history[0].bbox if track.history else current_bbox

        def _box_for_ts(target_t: float) -> tuple[tuple[float, float, float, float], tuple[int, int, int]]:
            if not track.history or target_t < first_hist_ts - 0.35:
                return first_hist_bbox, (0, 220, 255)
            best = min(track.history, key=lambda m: abs(m.timestamp - target_t))
            return best.bbox, (0, 0, 255)

        sampled: list[tuple[str, np.ndarray]] = []
        for f_ts, frm in chosen:
            canvas = frm.copy()
            b, box_color = _box_for_ts(f_ts)
            bx1, by1, bx2, by2 = [int(round(v)) for v in b]
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), box_color, 2)
            if cx2 - cx1 >= 64 and cy2 - cy1 >= 64:
                canvas = canvas[cy1:cy2, cx1:cx2]
            rel = f_ts - timestamp
            tag = "T0.0s" if abs(rel) < 0.05 else f"T{rel:+.1f}s"
            sampled.append((tag, canvas))
        return sampled

    def _sample_vanish_frames(
        self,
        track: _PersonTrack,
        timestamp: float,
        current_frame: np.ndarray | None,
        last_bbox: tuple[float, float, float, float],
    ) -> list[tuple[str, np.ndarray]]:
        count = max(1, self.config.event_frame_count)
        source = list(self._global_frames)
        if current_frame is not None and (
            not source or abs(timestamp - source[-1][0]) > 0.05
        ):
            source.append((timestamp, current_frame))
        if not source:
            source = list(track.frame_ring)
        if not source:
            return []

        start_ts = track.last_seen_ts - 3.0
        window = [(t, f) for (t, f) in source if start_ts <= t <= timestamp + 1e-6]
        if len(window) < count:
            window = source[-count:]
        if len(window) <= count:
            chosen = window
        else:
            idxs = np.linspace(0, len(window) - 1, num=count, dtype=int)
            chosen = [window[int(i)] for i in idxs]

        fh, fw = chosen[-1][1].shape[:2]
        ux1, uy1, ux2, uy2 = last_bbox
        pad = max(80.0, 0.65 * max(ux2 - ux1, uy2 - uy1))
        cx1 = max(0, int(math.floor(ux1 - pad)))
        cy1 = max(0, int(math.floor(uy1 - pad)))
        cx2 = min(fw, int(math.ceil(ux2 + pad)))
        cy2 = min(fh, int(math.ceil(uy2 + pad)))

        sampled: list[tuple[str, np.ndarray]] = []
        for f_ts, frm in chosen:
            canvas = frm.copy()
            if f_ts <= track.last_seen_ts + 0.05 and track.history:
                best = min(track.history, key=lambda m: abs(m.timestamp - f_ts))
                b = best.bbox
                color = (0, 0, 255)
            else:
                b = last_bbox
                color = (0, 220, 255)
            bx1, by1, bx2, by2 = [int(round(v)) for v in b]
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)
            if cx2 - cx1 >= 64 and cy2 - cy1 >= 64:
                canvas = canvas[cy1:cy2, cx1:cx2]
            rel = f_ts - timestamp
            tag = "T0.0s" if abs(rel) < 0.05 else f"T{rel:+.1f}s"
            sampled.append((tag, canvas))
        return sampled

    def _reset_to_normal(self, track: _PersonTrack) -> None:
        track.state = FallState.NORMAL
        track.fallen_posture_start_ts = None
        track.suspect_start_ts = None
        track.last_fallen_ts = None
        track.upright_start_ts = None
        track.triggered_by_drop = False
        track.suspect_emitted = False
        track.had_pre_vanish_anomaly = False
        track.vanish_anomaly_ts = None
        track.vanish_emitted = False
        track.pre_fall_frame = None
        track.suspect_frame = None

    def _step_state_machine(
        self,
        track: _PersonTrack,
        metrics: FrameMetrics,
        frame: np.ndarray | None,
    ) -> FallEvent | None:
        cfg = self.config
        ts = metrics.timestamp

        if track.rejected_until_ts is not None and ts < track.rejected_until_ts:
            return None

        is_anomaly = (
            track.state in (FallState.SUSPECTED, FallState.FALLEN)
            or metrics.is_fallen_posture
            or metrics.has_recent_drop
            or (metrics.drop_speed >= 0.35 and metrics.height_ratio <= 0.78)
            or (
                metrics.torso_angle is not None
                and metrics.torso_angle >= 45.0
                and metrics.height_ratio <= 0.80
            )
        )
        if len(track.history) >= 3 and is_anomaly:
            track.had_pre_vanish_anomaly = True
            track.vanish_anomaly_ts = ts
        elif (
            track.state == FallState.NORMAL
            and metrics.is_upright_posture
            and track.vanish_anomaly_ts is not None
            and (ts - track.vanish_anomaly_ts) >= 1.5
        ):
            track.had_pre_vanish_anomaly = False
            track.vanish_emitted = False

        if metrics.is_fallen_posture:
            track.last_fallen_ts = ts
            track.upright_start_ts = None
            if track.fallen_posture_start_ts is None:
                track.fallen_posture_start_ts = ts
        else:
            if metrics.is_upright_posture:
                if track.upright_start_ts is None:
                    track.upright_start_ts = ts
            else:
                track.upright_start_ts = None

        if track.state == FallState.NORMAL:
            if not metrics.is_fallen_posture:
                if (
                    track.last_fallen_ts is not None
                    and (ts - track.last_fallen_ts) > cfg.posture_grace_seconds
                ):
                    track.fallen_posture_start_ts = None
                return None

            posture_dur = (
                ts - track.fallen_posture_start_ts
                if track.fallen_posture_start_ts is not None
                else 0.0
            )
            if metrics.has_recent_drop or posture_dur >= 0.6:
                track.state = FallState.SUSPECTED
                track.suspect_start_ts = (
                    ts if metrics.has_recent_drop else track.fallen_posture_start_ts
                )
                track.triggered_by_drop = metrics.has_recent_drop
                if frame is not None:
                    track.pre_fall_frame = self._pick_pre_fall_frame(track, ts)
                    track.suspect_frame = (
                        self._global_frames[-1][1] if self._global_frames else frame.copy()
                    )
            return None

        if not metrics.is_fallen_posture:
            if (
                track.upright_start_ts is not None
                and (ts - track.upright_start_ts) >= cfg.recover_seconds
            ):
                self._reset_to_normal(track)
                return None

            grace = (
                cfg.posture_grace_seconds
                if track.state == FallState.SUSPECTED
                else cfg.recover_seconds
            )
            if track.last_fallen_ts is not None and (ts - track.last_fallen_ts) > grace:
                self._reset_to_normal(track)
                return None

        if track.state == FallState.SUSPECTED:
            if metrics.has_recent_drop:
                track.triggered_by_drop = True

            dwell = ts - (
                track.suspect_start_ts if track.suspect_start_ts is not None else ts
            )
            confirmed = False
            if track.triggered_by_drop:
                confirmed = dwell >= cfg.confirm_seconds
            else:
                confirmed = (
                    dwell >= cfg.slow_confirm_seconds
                    and metrics.center_speed <= cfg.stillness_speed_thresh
                )

            if confirmed:
                key_frames = self._sample_event_frames(track, ts, frame, metrics.bbox)

                candidate = FallEvent(
                    track_id=track.track_id,
                    timestamp=ts,
                    bbox=metrics.bbox,
                    dwell_seconds=dwell,
                    triggered_by_drop=track.triggered_by_drop,
                    torso_angle=metrics.torso_angle,
                    drop_speed=metrics.drop_speed,
                    key_frames=key_frames,
                    trigger_state=FallState.FALLEN,
                )
                ok, reason = self.verifier.verify(candidate)
                if not ok:
                    self._reset_to_normal(track)
                    return None

                candidate.verifier_reason = reason
                track.state = FallState.FALLEN
                if (
                    track.last_alert_ts is None
                    or (ts - track.last_alert_ts) >= cfg.alert_cooldown_seconds
                ):
                    track.last_alert_ts = ts
                    track.last_vlm_submit_ts = ts
                    return candidate

            elif (
                cfg.emit_on_suspected
                and not track.suspect_emitted
                and dwell >= cfg.suspect_emit_seconds
                and (
                    track.last_vlm_submit_ts is None
                    or (ts - track.last_vlm_submit_ts) >= cfg.alert_cooldown_seconds
                )
            ):
                track.suspect_emitted = True
                track.last_vlm_submit_ts = ts
                key_frames = self._sample_event_frames(track, ts, frame, metrics.bbox)
                return FallEvent(
                    track_id=track.track_id,
                    timestamp=ts,
                    bbox=metrics.bbox,
                    dwell_seconds=dwell,
                    triggered_by_drop=track.triggered_by_drop,
                    torso_angle=metrics.torso_angle,
                    drop_speed=metrics.drop_speed,
                    key_frames=key_frames,
                    trigger_state=FallState.SUSPECTED,
                )

        return None

    def _try_handoff_track(
        self,
        new_track_id: int,
        bbox: tuple[float, float, float, float],
        timestamp: float,
        current_ids: set[int],
    ) -> _PersonTrack | None:
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        best_old: _PersonTrack | None = None
        best_dist = float("inf")

        for old_id, tr in self._tracks.items():
            if old_id in current_ids or not tr.history:
                continue
            dt = timestamp - tr.last_seen_ts
            if dt <= 0.0 or dt > 1.5:
                continue
            recent_drop = any(m.has_recent_drop for m in tr.history)
            if tr.state == FallState.NORMAL and not recent_drop:
                continue
            last_cx, last_cy = tr.history[-1].center_xy
            dist = math.hypot(cx - last_cx, cy - last_cy)
            max_dist = max(80.0, 0.9 * max(tr.ref_height, 1.0))
            if dist <= max_dist and dist < best_dist:
                best_dist = dist
                best_old = tr

        if best_old is None:
            return None

        del self._tracks[best_old.track_id]
        best_old.track_id = new_track_id
        return best_old

    def _check_vanished_tracks(
        self,
        timestamp: float,
        current_ids: set[int],
        statuses: dict[int, TrackStatus],
        frame: np.ndarray | None,
    ) -> list[FallEvent]:
        cfg = self.config
        events: list[FallEvent] = []
        for tid, tr in self._tracks.items():
            if (
                tid in current_ids
                or tr.vanish_emitted
                or not tr.had_pre_vanish_anomaly
                or tr.state == FallState.FALLEN
            ):
                continue
            if len(tr.history) < 3 or (tr.last_seen_ts - tr.history[0].timestamp) < 0.4:
                continue
            if tr.vanish_anomaly_ts is None or (tr.last_seen_ts - tr.vanish_anomaly_ts) > 1.5:
                continue
            if tr.rejected_until_ts is not None and timestamp < tr.rejected_until_ts:
                continue

            last_m = tr.history[-1]
            last_bbox = last_m.bbox
            if self._last_frame_shape is not None and tr.state == FallState.NORMAL:
                fh, fw = self._last_frame_shape
                m = cfg.edge_margin_ratio
                if (
                    last_bbox[0] <= fw * m
                    or last_bbox[2] >= fw * (1.0 - m)
                    or last_bbox[1] <= fh * m
                ):
                    continue

            last_cx, last_cy = last_m.center_xy
            reappear_dist = 0.85 * max(tr.ref_height, 80.0)
            if any(
                st.metrics.is_upright_posture
                and math.hypot(
                    st.metrics.center_xy[0] - last_cx,
                    st.metrics.center_xy[1] - last_cy,
                ) <= reappear_dist
                for st in statuses.values()
            ):
                tr.had_pre_vanish_anomaly = False
                continue

            vanish_dur = timestamp - tr.last_seen_ts
            if vanish_dur >= cfg.vanish_confirm_seconds:
                key_frames = self._sample_vanish_frames(tr, timestamp, frame, last_bbox)
                max_drop = max(m.drop_speed for m in tr.history)
                ev = FallEvent(
                    track_id=tid,
                    timestamp=timestamp,
                    bbox=last_bbox,
                    dwell_seconds=vanish_dur,
                    triggered_by_drop=True,
                    torso_angle=last_m.torso_angle,
                    drop_speed=max_drop,
                    key_frames=key_frames,
                    trigger_state=FallState.VANISHED,
                )
                ok, reason = self.verifier.verify(ev)
                tr.vanish_emitted = True
                if ok:
                    ev.verifier_reason = reason
                    events.append(ev)
        return events

    def _prune_stale_tracks(self, timestamp: float) -> None:
        cfg = self.config
        stale = []
        for tid, tr in self._tracks.items():
            ttl = cfg.track_ttl_seconds
            if cfg.enable_vanish_detection and tr.had_pre_vanish_anomaly and not tr.vanish_emitted:
                ttl = max(ttl, cfg.vanish_confirm_seconds + 1.0)
            if (timestamp - tr.last_seen_ts) > ttl:
                stale.append(tid)
        for tid in stale:
            del self._tracks[tid]
