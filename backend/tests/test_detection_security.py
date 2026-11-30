"""Security and upload robustness unit tests for detection and health endpoints.

Verifies:
1. Strict 401 Unauthorized enforcement across all detection endpoints and aliases
   (/api/detect/image, /detect/image, /api/v1/detect/image,
    /api/detect/video, /detect/video, /api/v1/detect/video).
2. Authenticated valid image uploads return 200.
3. Oversized image uploads (>15 MB) return 413.
4. Invalid image formats / magic bytes return 415.
5. Oversized video uploads (>100 MB) return 413.
6. Invalid video formats / magic bytes return 415.
7. Health and model status endpoints accurately report model readiness,
   distinguish Transformer from Farneback Optical Flow fallback,
   and mandate human verification for risk assessments.
"""

from __future__ import annotations

import io
import os
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import app, services
from camera_worker import CameraManager
from tests.support import StoreFixture


class TestDetectionSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = StoreFixture()
        services.store = cls.fx.store
        services.manager = CameraManager(cls.fx.store, lambda: None, services.hub.publish)
        user = services.store.create_user("sec_operator", "SecOperator123!", "operator")
        session = services.store.create_session(user["id"])
        cls.token = session["token"]
        cls.headers = {"Authorization": f"Bearer {cls.token}"}
        cls.client = TestClient(app)

        # Generate a valid tiny JPEG image
        dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
        _, enc = cv2.imencode(".jpg", dummy_img)
        cls.valid_jpeg_bytes = enc.tobytes()

    @classmethod
    def tearDownClass(cls):
        try:
            if services.manager:
                services.manager.shutdown()
        except Exception:
            pass
        cls.fx.close()

    def test_unauthenticated_image_endpoints_return_401(self):
        """Verify all image detection endpoints reject unauthenticated requests with 401."""
        endpoints = [
            "/api/detect/image",
            "/detect/image",
            "/api/v1/detect/image",
        ]
        for ep in endpoints:
            with self.subTest(endpoint=ep):
                resp = self.client.post(
                    ep,
                    files={"file": ("test.jpg", self.valid_jpeg_bytes, "image/jpeg")},
                    data={"camera_id": "test_cam"},
                )
                self.assertEqual(resp.status_code, 401, f"{ep} allowed unauthenticated access")

    def test_unauthenticated_video_endpoints_return_401(self):
        """Verify all video detection endpoints reject unauthenticated requests with 401."""
        endpoints = [
            "/api/detect/video",
            "/detect/video",
            "/api/v1/detect/video",
        ]
        # Minimal valid MP4 header (ftyp box at offset 4)
        mp4_header = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2mp41"
        for ep in endpoints:
            with self.subTest(endpoint=ep):
                resp = self.client.post(
                    ep,
                    files={"file": ("test.mp4", mp4_header, "video/mp4")},
                    data={"camera_id": "test_cam"},
                )
                self.assertEqual(resp.status_code, 401, f"{ep} allowed unauthenticated access")

    def test_invalid_token_returns_401(self):
        """Verify invalid or forged bearer tokens return 401."""
        resp = self.client.post(
            "/api/detect/image",
            headers={"Authorization": "Bearer forged-or-expired-token-xyz"},
            files={"file": ("test.jpg", self.valid_jpeg_bytes, "image/jpeg")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp.status_code, 401)

    def test_authenticated_valid_image_returns_200(self):
        """Verify valid image upload with authentication returns 200 and expected payload."""
        resp = self.client.post(
            "/api/detect/image",
            headers=self.headers,
            files={"file": ("test.jpg", self.valid_jpeg_bytes, "image/jpeg")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertIn("person_count", data)
        self.assertIn("detections", data)
        self.assertTrue(data.get("fall_heuristic_experimental"))

    def test_oversized_image_upload_returns_413(self):
        """Verify streaming chunked upload rejects images exceeding 15 MB with 413."""
        # Create an oversized payload: 15 MB + 128 KB
        # Starts with valid JPEG magic bytes so it passes the format check
        oversized_len = 15 * 1024 * 1024 + 128 * 1024
        header = b"\xff\xd8\xff\xe0" + b"\x00" * (128 * 1024)

        class StreamingOversized:
            def __init__(self, total_size: int, head: bytes):
                self.total_size = total_size
                self.head = head
                self.sent = 0

            def read(self, size: int = 65536) -> bytes:
                if self.sent >= self.total_size:
                    return b""
                if self.sent == 0:
                    chunk = self.head[:size]
                else:
                    chunk = b"\x00" * min(size, self.total_size - self.sent)
                self.sent += len(chunk)
                return chunk

        stream = StreamingOversized(oversized_len, header)
        resp = self.client.post(
            "/api/detect/image",
            headers=self.headers,
            files={"file": ("large.jpg", stream, "image/jpeg")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp.status_code, 413, "Oversized image did not trigger 413")
        self.assertIn("15 MB", resp.text)

    def test_invalid_image_magic_bytes_returns_415(self):
        """Verify non-image files (e.g. text or executables disguised as .jpg) return 415."""
        # 1. Plain text disguised as JPEG
        resp_txt = self.client.post(
            "/api/detect/image",
            headers=self.headers,
            files={"file": ("exploit.jpg", b"Hello, this is just plain text content masquerading as image", "image/jpeg")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp_txt.status_code, 415)

        # 2. Windows PE executable header disguised as PNG
        resp_exe = self.client.post(
            "/api/detect/image",
            headers=self.headers,
            files={"file": ("malware.png", b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff", "image/png")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp_exe.status_code, 415)

    def test_invalid_video_magic_bytes_returns_415(self):
        """Verify non-video files disguised as .mp4 return 415."""
        resp_txt = self.client.post(
            "/api/detect/video",
            headers=self.headers,
            files={"file": ("fake_video.mp4", b"Not a real video file stream data", "video/mp4")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp_txt.status_code, 415)

    def test_oversized_video_upload_returns_413(self):
        """Verify streaming chunked upload rejects videos exceeding 100 MB with 413."""
        oversized_len = 100 * 1024 * 1024 + 256 * 1024
        header = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * (64 * 1024)

        class StreamingOversizedVideo:
            def __init__(self, total_size: int, head: bytes):
                self.total_size = total_size
                self.head = head
                self.sent = 0

            def read(self, size: int = 65536) -> bytes:
                if self.sent >= self.total_size:
                    return b""
                if self.sent == 0:
                    chunk = self.head[:size]
                else:
                    chunk = b"\x00" * min(size, self.total_size - self.sent)
                self.sent += len(chunk)
                return chunk

        stream = StreamingOversizedVideo(oversized_len, header)
        resp = self.client.post(
            "/api/detect/video",
            headers=self.headers,
            files={"file": ("large_video.mp4", stream, "video/mp4")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp.status_code, 413, "Oversized video did not trigger 413")
        self.assertIn("100 MB", resp.text)

    def test_health_and_models_status_accurate_readiness(self):
        """Verify /api/health and /api/models/status accurately report model readiness."""
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        # Risk Model checks
        self.assertIn("risk_model_trained", data)
        self.assertIn("risk_model_type", data)
        self.assertIn(data["risk_model_type"], ("xgboost", "gradient_boosting", "untrained"))
        self.assertEqual(data.get("risk_model_status"), "experimental/baseline")
        self.assertTrue(data.get("human_verification_mandated"))

        # VideoMAE checks: must distinguish Transformer from Farneback Optical Flow fallback
        vmae_status = data.get("videomae_status")
        vmae_mode = data.get("videomae_mode")
        transformer_avail = data.get("videomae_transformer_available")

        self.assertIn(vmae_status, ("loaded", "fallback"))
        if vmae_status == "fallback":
            self.assertEqual(vmae_mode, "Farneback Optical Flow")
            self.assertFalse(transformer_avail)
            # NEVER report VideoMAE as active when in fallback mode
            self.assertNotEqual(data["models"]["videomae"].get("status"), "active")
        else:
            self.assertEqual(vmae_mode, "transformer")
            self.assertTrue(transformer_avail)

        # /api/models/status check
        models_resp = self.client.get("/api/models/status")
        self.assertEqual(models_resp.status_code, 200)
        models_data = models_resp.json()
        self.assertIn("videomae", models_data)
        self.assertIn("risk_engine", models_data)
        self.assertIn("person_detector", models_data)
        self.assertTrue(models_data["risk_engine"].get("human_verification_mandated"))
        self.assertEqual(models_data["risk_engine"].get("status"), "experimental/baseline")

    def test_video_upload_max_processed_frames_cap_and_sampling(self):
        """Verify video upload strictly caps processed frames to MAX_PROCESSED_FRAMES and samples frames."""
        import tempfile
        import os

        # Generate a 20-frame video
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            tpath = f.name
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(tpath, fourcc, 10.0, (64, 64))
            for i in range(20):
                frame = np.ones((64, 64, 3), dtype=np.uint8) * (i * 10 % 255)
                writer.write(frame)
            writer.release()
            with open(tpath, "rb") as f:
                video_bytes = f.read()
        finally:
            if os.path.exists(tpath):
                os.unlink(tpath)

        # Set MAX_PROCESSED_FRAMES to 5
        orig_max = os.environ.get("MAX_PROCESSED_FRAMES")
        os.environ["MAX_PROCESSED_FRAMES"] = "5"
        try:
            resp = self.client.post(
                "/api/detect/video",
                headers=self.headers,
                files={"file": ("test_long.mp4", video_bytes, "video/mp4")},
                data={"camera_id": "test_cam"},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn("camera_id", data)
            self.assertIn("fps", data)
            self.assertIn("frame_count", data)
            self.assertIn("processed_frames", data)
            self.assertIn("results", data)
            self.assertLessEqual(data["processed_frames"], 5)
            self.assertLessEqual(len(data["results"]), 5)
        finally:
            if orig_max is not None:
                os.environ["MAX_PROCESSED_FRAMES"] = orig_max
            else:
                os.environ.pop("MAX_PROCESSED_FRAMES", None)

    def test_health_pose_status_and_real_yolo_pose_truthfulness(self):
        """Verify health endpoint accurately reports pose estimation status and does not falsely claim real pose."""
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("models", data)
        self.assertIn("pose_estimator", data["models"])
        pose_info = data["models"]["pose_estimator"]
        self.assertIn("status", pose_info)
        self.assertIn("inference_mode", pose_info)
        self.assertIn("is_real_yolo_pose", pose_info)

        # If not active or if in heuristic fallback, is_real_yolo_pose MUST be False
        if pose_info["inference_mode"] == "bbox_heuristic":
            self.assertFalse(pose_info["is_real_yolo_pose"])


if __name__ == "__main__":
    unittest.main()
