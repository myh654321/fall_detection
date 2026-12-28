from __future__ import annotations

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import unittest
from urllib.parse import parse_qs, urlsplit

import numpy as np

from ere_client import (
    EreAlarmClient,
    EreConfig,
    build_ere_signature,
    load_ere_config,
)


def _parse_multipart_parts(content_type: str, body: bytes) -> dict[str, tuple[str | None, bytes]]:
    boundary = ""
    for item in content_type.split(";"):
        item = item.strip()
        if item.startswith("boundary="):
            boundary = item[len("boundary=") :].strip('"')
            break
    if not boundary:
        raise ValueError(f"missing boundary in Content-Type: {content_type}")

    sep = f"--{boundary}".encode("utf-8")
    parts: dict[str, tuple[str | None, bytes]] = {}
    for chunk in body.split(sep):
        chunk = chunk.strip(b"\r\n")
        if not chunk or chunk == b"--":
            continue
        header_raw, _, content = chunk.partition(b"\r\n\r\n")
        headers_text = header_raw.decode("utf-8", errors="replace")
        name = None
        filename = None
        for line in headers_text.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                for token in line.split(";"):
                    token = token.strip()
                    if token.startswith("name="):
                        name = token[len("name=") :].strip('"')
                    elif token.startswith("filename="):
                        filename = token[len("filename=") :].strip('"')
        if name is not None:
            parts[name] = (filename, content)
    return parts


class TestEreClient(unittest.TestCase):
    def test_build_ere_signature_matches_go_default_signer(self) -> None:
        sig, sign_str = build_ere_signature(
            "ai-campus-demo",
            "demo-secret-123456",
            "1766024000",
            {"cameraId": "CAM_01"},
        )
        expected_str = "appid=ai-campus-demo&cameraid=cam_01&timestamp=1766024000"
        expected_sig = hmac.new(
            b"demo-secret-123456",
            expected_str.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        self.assertEqual(sign_str, expected_str)
        self.assertEqual(sig, expected_sig)

    def test_build_ere_signature_skips_empty_and_sorts_with_appid_first(self) -> None:
        _, sign_str = build_ere_signature(
            "MyApp",
            "sec",
            "1700000000",
            {
                "zKey": "VAL",
                "emptyStr": "",
                "noneVal": None,
                "emptyList": [],
                "tags": ["a", "b", "c"],
                "aKey": "1",
            },
        )
        self.assertEqual(
            sign_str,
            "appid=myapp&akey=1&tags=3&timestamp=1700000000&zkey=val",
        )

    def test_load_ere_config(self) -> None:
        cfg_path = Path(__file__).resolve().parent / "ere_config.json"
        cfg = load_ere_config(cfg_path)
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.app_id, "ai-campus-demo")
        self.assertEqual(cfg.camera_id, "CAM_01")
        self.assertAlmostEqual(cfg.cooldown_seconds, 120.0)

    def test_send_alarm_multipart_and_cooldown(self) -> None:
        received: list[dict] = []

        class MockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                received.append(
                    {
                        "path": self.path,
                        "headers": dict(self.headers),
                        "body": body,
                    }
                )
                resp_bytes = json.dumps(
                    {
                        "code": 0,
                        "msg": "ok",
                        "data": {
                            "rescueId": 42,
                            "groupId": "102000042",
                            "pictureUrl": "",
                            "deduped": False,
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

            def log_message(self, format: str, *args) -> None:
                return

        server = HTTPServer(("127.0.0.1", 0), MockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = EreConfig(
                enabled=True,
                webhook_url=f"http://127.0.0.1:{port}/v3/rescue/ai/alarm",
                app_id="ai-campus-demo",
                app_secret="demo-secret-123456",
                camera_id="CAM_01",
                location_desc="第三教学楼3F走廊",
                wgs84_lat=22.5431,
                wgs84_lng=114.0579,
                cooldown_seconds=120.0,
                max_retries=0,
            )
            client = EreAlarmClient(cfg)

            dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
            res1 = client.send_alarm(
                vlm_reason="人员突然倒地未起身",
                confidence=0.92,
                occurred_at=1766024000,
                grid_image=dummy_img,
            )
            self.assertTrue(res1.ok)
            self.assertFalse(res1.deduped)
            self.assertEqual(res1.rescue_id, 42)
            self.assertEqual(res1.group_id, "102000042")
            self.assertEqual(len(received), 1)

            req1 = received[0]
            ct1 = req1["headers"]["Content-Type"]
            self.assertTrue(ct1.startswith("multipart/form-data"))
            parsed_url = urlsplit(req1["path"])
            self.assertEqual(parse_qs(parsed_url.query).get("cameraId"), ["CAM_01"])

            ts = req1["headers"]["signature-timestamp"]
            expected_sig, _ = build_ere_signature(
                cfg.app_id, cfg.app_secret, ts, {"cameraId": "CAM_01"}
            )
            self.assertEqual(req1["headers"]["app-id"], cfg.app_id)
            self.assertEqual(req1["headers"]["signature"], expected_sig)

            parts1 = _parse_multipart_parts(ct1, req1["body"])
            self.assertIn("payload", parts1)
            self.assertIn("image", parts1)
            payload1 = json.loads(parts1["payload"][1].decode("utf-8"))
            self.assertEqual(
                payload1,
                {
                    "cameraId": "CAM_01",
                    "locationDesc": "第三教学楼3F走廊",
                    "wgs84Lat": 22.5431,
                    "wgs84Lng": 114.0579,
                    "vlmReason": "人员突然倒地未起身",
                    "confidence": 0.92,
                    "occurredAt": 1766024000,
                },
            )
            self.assertTrue(parts1["image"][1].startswith(b"\xff\xd8"))

            res2 = client.send_alarm(
                vlm_reason="重复触发",
                confidence=0.95,
            )
            self.assertTrue(res2.ok)
            self.assertTrue(res2.deduped)
            self.assertEqual(len(received), 1)

            res3 = client.send_alarm(
                vlm_reason="无图强制推送",
                confidence=0.88,
                occurred_at=1766024005,
                force=True,
            )
            self.assertTrue(res3.ok)
            self.assertEqual(len(received), 2)
            ct3 = received[1]["headers"]["Content-Type"]
            self.assertTrue(ct3.startswith("multipart/form-data"))
            parts3 = _parse_multipart_parts(ct3, received[1]["body"])
            self.assertIn("payload", parts3)
            self.assertNotIn("image", parts3)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
