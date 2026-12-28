from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
import requests


@dataclass
class VLMVerdict:

    is_person: bool
    is_fall: bool
    confidence: float
    reason: str
    latency_sec: float
    severity: str = "none"
    raw_text: str = ""


def _localhost_session() -> requests.Session:
    sess = requests.Session()
    sess.trust_env = False
    return sess


def is_ollama_ready(base_url: str = "http://127.0.0.1:11434", timeout: float = 2.0) -> bool:
    try:
        resp = _localhost_session().get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def ensure_ollama_running(
    ollama_dir: Path | str,
    models_dir: Path | str,
    base_url: str = "http://127.0.0.1:11434",
    wait_seconds: float = 20.0,
) -> subprocess.Popen | None:
    if is_ollama_ready(base_url):
        return None

    ollama_exe = Path(ollama_dir) / "ollama.exe"
    if not ollama_exe.exists():
        raise FileNotFoundError(
            f"未找到便携版 Ollama：{ollama_exe}，请先下载解压或使用 --no-vlm 运行。"
        )

    models_path = Path(models_dir)
    tmp_path = models_path.parent / "tmp"
    models_path.mkdir(parents=True, exist_ok=True)
    tmp_path.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OLLAMA_MODELS"] = str(models_path)
    env["OLLAMA_TMPDIR"] = str(tmp_path)
    host_part = base_url.replace("http://", "").replace("https://", "").strip("/")
    env["OLLAMA_HOST"] = host_part

    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        [str(ollama_exe), "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Ollama 启动后意外退出（exit={proc.returncode}）")
        if is_ollama_ready(base_url, timeout=1.5):
            return proc
        time.sleep(0.4)

    proc.terminate()
    raise TimeoutError(f"等待 Ollama 服务就绪超时（>{wait_seconds}s）")


def build_grid_image(
    key_frames: list[tuple[str, np.ndarray]],
    max_frames: int = 6,
    tile_width: int = 420,
) -> np.ndarray | None:
    if not key_frames:
        return None

    frames = key_frames[-max_frames:]
    base_h, base_w = frames[0][1].shape[:2]
    tile_h = max(120, int(round(base_h * (tile_width / max(1, base_w)))))

    tiles: list[np.ndarray] = []
    for tag, frm in frames:
        resized = cv2.resize(frm, (tile_width, tile_h))
        cv2.rectangle(resized, (0, 0), (150, 28), (20, 20, 20), -1)
        cv2.putText(
            resized,
            tag,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(resized)

    if len(tiles) <= 3:
        return cv2.hconcat(tiles)

    cols = 3
    while len(tiles) < 6:
        blank = np.full((tile_h, tile_width, 3), 24, dtype=np.uint8)
        tiles.append(blank)

    row1 = cv2.hconcat(tiles[:cols])
    row2 = cv2.hconcat(tiles[cols:6])
    return cv2.vconcat([row1, row2])


def _extract_json_dict(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty VLM response")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if not m:
            raise
        return json.loads(m.group(0))


class OllamaVLMVerifier:

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3-vl:4b-instruct",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._session = _localhost_session()

    def verify_image(self, image_bgr: np.ndarray, extra_hint: str = "") -> VLMVerdict:
        t0 = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return VLMVerdict(
                is_person=True,
                is_fall=False,
                confidence=0.0,
                reason="图片编码失败",
                latency_sec=time.perf_counter() - t0,
            )

        img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt = (
            "你是一个校园安全监控跌倒与突发晕倒审核员。图片是按时间顺序排列的连续画面拼图（从左到右、从上到下），"
            "红色框标出正在追踪的目标；如果出现黄色框，表示目标回溯位置或目标倒下后被遮挡物挡住的位置。\n"
            "请严格聚焦框内对象，结合前后帧变化，判断三个字段：\n"
            "1. is_person：框内主要是真实的人体吗？如果是沙发、椅子、雪堆、杂物、影子等误检，填 false。\n"
            "2. is_fall：是否发生了跌倒、滑倒、翻倒或突然昏迷瘫倒？正常走路、坐椅子、弯腰系鞋带、下蹲、锻炼填 false。\n"
            "3. severity（紧急程度，仅三选一）：\n"
            '   - "none"：不是人，或正常动作，或没有发生跌倒/晕倒。\n'
            '   - "minor"：轻度滑倒或嬉闹倒地，但后续帧明显已在自己撑起/站起/走开，或明显只是普通玩耍无危险。\n'
            '   - "emergency"：发生摔倒/突然晕倒/伏案昏迷/从座位翻倒后持续倒地不起、姿势致命异常、旁边有人慌忙搀扶救人，'
            "或向桌椅/护栏等遮挡物后方跌落后一直未起身复现。\n"
            '请严格只输出 JSON：{"is_person": true/false, "is_fall": true/false, '
            '"severity": "none"|"minor"|"emergency", "confidence": 0.0到1.0的小数, '
            '"reason": "不超过25字的简短中文理由"}'
        )
        if extra_hint:
            prompt = f"{prompt}\n补充信息：{extra_hint}"

        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,
                "num_ctx": 4096,
                "num_predict": 200,
            },
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [img_b64],
                }
            ],
        }

        try:
            resp = self._session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = str(data.get("message", {}).get("content", "")).strip()
            parsed = _extract_json_dict(raw_text)
            is_person = bool(parsed.get("is_person", False))
            is_fall = bool(parsed.get("is_fall", False))
            raw_sev = str(parsed.get("severity", "")).strip().lower()
            if raw_sev not in ("none", "minor", "emergency"):
                raw_sev = "emergency" if (is_person and is_fall) else "none"
            if not is_person:
                is_fall = False
                raw_sev = "none"
            elif raw_sev in ("minor", "emergency"):
                is_fall = True
            elif not is_fall:
                raw_sev = "none"

            conf = float(parsed.get("confidence", 0.5))
            conf = max(0.0, min(1.0, conf))
            reason = str(parsed.get("reason", "无说明")).strip() or "无说明"
            return VLMVerdict(
                is_person=is_person,
                is_fall=is_fall,
                confidence=conf,
                reason=reason,
                latency_sec=time.perf_counter() - t0,
                severity=raw_sev,
                raw_text=raw_text,
            )
        except Exception as exc:
            return VLMVerdict(
                is_person=True,
                is_fall=False,
                confidence=0.0,
                reason=f"VLM调用失败: {exc}",
                latency_sec=time.perf_counter() - t0,
            )


class AsyncVLMWorker:

    def __init__(self, verifier: OllamaVLMVerifier, max_queue: int = 8) -> None:
        self.verifier = verifier
        self._queue: queue.Queue[tuple[Any, np.ndarray, str, Callable[[Any, VLMVerdict], None]] | None] = (
            queue.Queue(maxsize=max_queue)
        )
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._in_flight = 0
        self._stopped = False
        self._thread = threading.Thread(target=self._run_loop, name="AsyncVLMWorker", daemon=True)
        self._thread.start()

    @property
    def pending_count(self) -> int:
        with self._lock:
            return self._in_flight

    def submit(
        self,
        payload: Any,
        grid_image: np.ndarray,
        hint: str,
        callback: Callable[[Any, VLMVerdict], None],
    ) -> bool:
        with self._lock:
            if self._stopped:
                return False
            try:
                self._queue.put_nowait((payload, grid_image, hint, callback))
            except queue.Full:
                return False
            self._in_flight += 1
            return True

    def wait_all(self, timeout: float = 60.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._in_flight > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=3.0)

    def _run_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            payload, grid_img, hint, callback = item
            try:
                verdict = self.verifier.verify_image(grid_img, extra_hint=hint)
                callback(payload, verdict)
            except Exception as exc:
                print(f"[WARN] AsyncVLMWorker task error: {exc}")
            finally:
                with self._cond:
                    self._in_flight = max(0, self._in_flight - 1)
                    if self._in_flight == 0:
                        self._cond.notify_all()
                self._queue.task_done()
