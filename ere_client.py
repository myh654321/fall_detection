from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import cv2
import numpy as np
import requests


@dataclass
class EreConfig:

    enabled: bool = True
    webhook_url: str = "http://127.0.0.1:9105/v3/rescue/ai/alarm"
    app_id: str = "ai-campus-demo"
    app_secret: str = "demo-secret-123456"
    camera_id: str = "CAM_01"
    location_desc: str = "第三教学楼3F走廊"
    wgs84_lat: float = 22.5431
    wgs84_lng: float = 114.0579
    cooldown_seconds: float = 120.0
    timeout_seconds: float = 10.0
    max_retries: int = 2
    verify_tls: bool = True


@dataclass
class ErePushResult:

    ok: bool
    deduped: bool = False
    rescue_id: int = 0
    group_id: str = ""
    picture_url: str = ""
    status_code: int = 0
    error: str = ""


def load_ere_config(path: Path | str) -> EreConfig:
    cfg_path = Path(path)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"ere 配置文件格式错误（应为 JSON 对象）：{cfg_path}")

    defaults = EreConfig()
    return EreConfig(
        enabled=bool(raw.get("enabled", defaults.enabled)),
        webhook_url=str(raw.get("webhook_url", defaults.webhook_url)).strip(),
        app_id=str(raw.get("app_id", defaults.app_id)).strip(),
        app_secret=str(raw.get("app_secret", defaults.app_secret)),
        camera_id=str(raw.get("camera_id", defaults.camera_id)).strip(),
        location_desc=str(raw.get("location_desc", defaults.location_desc)).strip(),
        wgs84_lat=float(raw.get("wgs84_lat", defaults.wgs84_lat)),
        wgs84_lng=float(raw.get("wgs84_lng", defaults.wgs84_lng)),
        cooldown_seconds=float(raw.get("cooldown_seconds", defaults.cooldown_seconds)),
        timeout_seconds=float(raw.get("timeout_seconds", defaults.timeout_seconds)),
        max_retries=max(0, int(raw.get("max_retries", defaults.max_retries))),
        verify_tls=bool(raw.get("verify_tls", defaults.verify_tls)),
    )


def build_ere_signature(
    app_id: str,
    app_secret: str,
    timestamp: str,
    query_params: dict[str, Any] | None = None,
) -> tuple[str, str]:
    params: dict[str, Any] = {}
    if query_params:
        for k, v in query_params.items():
            params[k] = v
    params["appid"] = app_id
    params["timestamp"] = timestamp

    items: list[tuple[str, Any]] = []
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, str) and value == "":
            continue
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                continue
            processed: Any = len(value)
        else:
            processed = value
        items.append((str(key).lower(), processed))

    items.sort(key=lambda pair: (0 if pair[0] == "appid" else 1, pair[0]))
    sign_string = "&".join(f"{k}={v}" for k, v in items).lower()
    signature = hmac.new(
        app_secret.encode("utf-8"),
        sign_string.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return signature, sign_string


def _build_signed_url(base_url: str, camera_id: str) -> tuple[str, dict[str, Any]]:
    parts = urlsplit(base_url)
    pairs = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "cameraId"]
    if camera_id:
        pairs.append(("cameraId", camera_id))

    grouped: dict[str, list[str]] = {}
    for k, v in pairs:
        grouped.setdefault(k, []).append(v)

    query_map: dict[str, Any] = {}
    for k, values in grouped.items():
        query_map[k] = values[0] if len(values) == 1 else len(values)

    final_url = urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(pairs), parts.fragment)
    )
    return final_url, query_map


def _make_session(url: str) -> requests.Session:
    sess = requests.Session()
    host = (urlsplit(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        sess.trust_env = False
    return sess


class EreAlarmClient:

    def __init__(self, config: EreConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._last_sent_ts: dict[str, float] = {}

    def _is_in_cooldown(self, camera_id: str, now_ts: float) -> float:
        if self.config.cooldown_seconds <= 0:
            return 0.0
        with self._lock:
            last_ts = self._last_sent_ts.get(camera_id)
        if last_ts is None:
            return 0.0
        remaining = self.config.cooldown_seconds - (now_ts - last_ts)
        return remaining if remaining > 0 else 0.0

    def _mark_sent(self, camera_id: str, now_ts: float) -> None:
        with self._lock:
            self._last_sent_ts[camera_id] = now_ts

    @staticmethod
    def _resolve_image_bytes(
        image_bytes: bytes | None = None,
        image_path: Path | str | None = None,
        grid_image: np.ndarray | None = None,
    ) -> tuple[bytes | None, str]:
        if image_bytes is not None and len(image_bytes) > 0:
            return image_bytes, "grid.jpg"
        if image_path is not None:
            p = Path(image_path)
            if p.exists() and p.is_file():
                return p.read_bytes(), p.name
        if grid_image is not None:
            ok, buf = cv2.imencode(".jpg", grid_image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                return buf.tobytes(), "grid.jpg"
        return None, "grid.jpg"

    def send_alarm(
        self,
        vlm_reason: str,
        confidence: float,
        occurred_at: int | None = None,
        image_bytes: bytes | None = None,
        image_path: Path | str | None = None,
        grid_image: np.ndarray | None = None,
        filename: str = "grid.jpg",
        force: bool = False,
    ) -> ErePushResult:
        cfg = self.config
        if not cfg.enabled:
            return ErePushResult(ok=True, deduped=True, error="disabled")
        if not cfg.webhook_url:
            return ErePushResult(ok=False, error="webhook_url is empty")

        now_ts = time.monotonic()
        if not force:
            remaining = self._is_in_cooldown(cfg.camera_id, now_ts)
            if remaining > 0:
                print(
                    f"[ERE COOLDOWN] camera={cfg.camera_id} "
                    f"remaining={remaining:.1f}s skipped"
                )
                return ErePushResult(ok=True, deduped=True)

        resolved_bytes, resolved_name = self._resolve_image_bytes(
            image_bytes=image_bytes,
            image_path=image_path,
            grid_image=grid_image,
        )
        upload_name = filename if filename and filename != "grid.jpg" else resolved_name

        payload_obj = {
            "cameraId": cfg.camera_id,
            "locationDesc": cfg.location_desc,
            "wgs84Lat": cfg.wgs84_lat,
            "wgs84Lng": cfg.wgs84_lng,
            "vlmReason": vlm_reason,
            "confidence": float(confidence),
            "occurredAt": int(occurred_at if occurred_at is not None else time.time()),
        }
        payload_json = json.dumps(payload_obj, ensure_ascii=False)

        signed_url, query_map = _build_signed_url(cfg.webhook_url, cfg.camera_id)
        session = _make_session(signed_url)
        last_error = ""
        last_status = 0

        for attempt in range(cfg.max_retries + 1):
            ts_str = str(int(time.time()))
            signature, _ = build_ere_signature(
                cfg.app_id, cfg.app_secret, ts_str, query_map
            )
            headers = {
                "app-id": cfg.app_id,
                "signature-timestamp": ts_str,
                "signature": signature,
            }
            files: list[tuple[str, tuple[Any, ...]]] = [
                ("payload", (None, payload_json)),
            ]
            if resolved_bytes is not None:
                files.append(("image", (upload_name, resolved_bytes, "image/jpeg")))

            try:
                resp = session.post(
                    signed_url,
                    headers=headers,
                    files=files,
                    timeout=cfg.timeout_seconds,
                    verify=cfg.verify_tls,
                )
                last_status = resp.status_code
                if resp.status_code != 200:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                else:
                    body = resp.json()
                    if not isinstance(body, dict):
                        last_error = f"unexpected JSON response: {resp.text[:300]}"
                    elif body.get("code") == 0:
                        data = body.get("data") or {}
                        self._mark_sent(cfg.camera_id, time.monotonic())
                        return ErePushResult(
                            ok=True,
                            deduped=bool(data.get("deduped", False)),
                            rescue_id=int(data.get("rescueId", 0) or 0),
                            group_id=str(data.get("groupId", "") or ""),
                            picture_url=str(data.get("pictureUrl", "") or ""),
                            status_code=resp.status_code,
                        )
                    else:
                        last_error = (
                            f"biz code={body.get('code')} msg={body.get('msg', '')}"
                        )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < cfg.max_retries:
                time.sleep(float(attempt + 1))

        return ErePushResult(ok=False, status_code=last_status, error=last_error)


class AsyncEreAlarmWorker:

    def __init__(self, client: EreAlarmClient, max_queue: int = 16) -> None:
        self.client = client
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max_queue)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="ere-alarm-worker", daemon=True
        )
        self._thread.start()

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    def submit(
        self,
        vlm_reason: str,
        confidence: float,
        occurred_at: int | None = None,
        image_bytes: bytes | None = None,
        image_path: Path | str | None = None,
        grid_image: np.ndarray | None = None,
        filename: str = "grid.jpg",
        force: bool = False,
    ) -> bool:
        task = {
            "vlm_reason": vlm_reason,
            "confidence": confidence,
            "occurred_at": occurred_at,
            "image_bytes": image_bytes,
            "image_path": image_path,
            "grid_image": grid_image.copy() if grid_image is not None else None,
            "filename": filename,
            "force": force,
        }
        try:
            self._queue.put_nowait(task)
            return True
        except queue.Full:
            print(
                f"[ERE DROPPED] camera={self.client.config.camera_id} queue is full"
            )
            return False

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if task is None:
                self._queue.task_done()
                break
            try:
                result = self.client.send_alarm(**task)
                if result.ok:
                    if result.deduped and result.rescue_id == 0:
                        pass
                    else:
                        print(
                            f"[ERE PUSHED] camera={self.client.config.camera_id} "
                            f"rescueId={result.rescue_id} groupId={result.group_id} "
                            f"deduped={result.deduped} pictureUrl={result.picture_url}"
                        )
                else:
                    print(
                        f"[ERE FAILED] camera={self.client.config.camera_id} "
                        f"status={result.status_code} err={result.error}"
                    )
            except Exception as exc:
                print(
                    f"[ERE FAILED] camera={self.client.config.camera_id} "
                    f"unexpected={type(exc).__name__}: {exc}"
                )
            finally:
                self._queue.task_done()

    def wait_all(self, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.1)

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=3.0)


def _cli_main() -> int:
    parser = argparse.ArgumentParser(description="独立测试推送 AI 跌倒告警")
    parser.add_argument("--config", type=str, default="ere_config.json", help="配置文件路径")
    parser.add_argument("--image", type=str, default="", help="可选：6 帧拼图路径（*_grid.jpg）")
    parser.add_argument("--reason", type=str, default="联调测试：人员突然倒地未起身", help="VLM 判定原因")
    parser.add_argument("--confidence", type=float, default=0.92, help="置信度 (0~1)")
    parser.add_argument("--camera-id", type=str, default="", help="可选：覆盖配置中的 camera_id")
    parser.add_argument("--force", action="store_true", help="跳过本地冷却限制")
    args = parser.parse_args()

    cfg = load_ere_config(args.config)
    if args.camera_id:
        cfg.camera_id = args.camera_id
    client = EreAlarmClient(cfg)
    result = client.send_alarm(
        vlm_reason=args.reason,
        confidence=args.confidence,
        image_path=args.image if args.image else None,
        force=args.force,
    )
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
