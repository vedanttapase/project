"""Unit tests verifying the unified FastAPI entrypoint in main.py.

Verifies:
- main.py exports app from app.py
- /api/health and /health return 200 ready/degraded
- /api/cameras list, register, start, and stop
- /api/cameras/{id}/start starts real CameraManager worker and NEVER returns 501
- /api/incidents and /api/alerts
- /api/detect/image and /api/detect/video error handling and processing
- /ws WebSocket handshake and greeting
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from cryptography.fernet import Fernet

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from camera_worker import CameraManager
from main import app, services, get_store, get_manager
from tests.support import StoreFixture


class TestUnifiedEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = StoreFixture()
        services.store = cls.fx.store
        services.manager = CameraManager(cls.fx.store, lambda: None, services.hub.publish)
        user = services.store.create_user("admin_unified", "AdminPass123456!", "admin")
        session = services.store.create_session(user["id"])
        cls.token = session["token"]
        cls.headers = {"Authorization": f"Bearer {cls.token}"}
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        try:
            if services.manager:
                services.manager.shutdown()
        except Exception:
            pass
        cls.fx.close()

    def test_health_endpoints(self):
        for path in ("/api/health", "/health", "/api/v1/health"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200, f"Failed on path {path}")
            data = resp.json()
            self.assertIn("status", data)
            self.assertIn("database", data)
            self.assertIn("risk_model_trained", data)

    def test_cameras_start_never_501(self):
        # 1. Register camera
        cam_resp = self.client.post(
            "/api/cameras",
            headers=self.headers,
            json={"name": "Unified Test Cam", "source": "0", "zone": "Zone A"},
        )
        self.assertEqual(cam_resp.status_code, 201)
        cam = cam_resp.json()
        cam_id = cam["id"]

        # 2. List cameras
        list_resp = self.client.get("/api/cameras", headers=self.headers)
        self.assertEqual(list_resp.status_code, 200)

        # 3. Start camera - MUST NOT return 501
        start_resp = self.client.post(f"/api/cameras/{cam_id}/start", headers=self.headers)
        self.assertNotEqual(start_resp.status_code, 501, "start_camera must NEVER return 501")
        self.assertEqual(start_resp.status_code, 200)
        start_data = start_resp.json()
        self.assertIn("state", start_data)

        # 4. Stop camera
        stop_resp = self.client.post(f"/api/cameras/{cam_id}/stop", headers=self.headers)
        self.assertEqual(stop_resp.status_code, 200)

    def test_incidents_and_alerts_endpoints(self):
        inc_resp = self.client.get("/api/incidents", headers=self.headers)
        self.assertEqual(inc_resp.status_code, 200)

        alt_resp = self.client.get("/api/alerts", headers=self.headers)
        self.assertEqual(alt_resp.status_code, 200)

    def test_alerts_and_incidents_traceability_metadata(self):
        """Verify alerts and incidents always carry accurate, traceable camera_id, camera_name, and ISO timestamp."""
        # Register a named camera
        cam_resp = self.client.post(
            "/api/cameras",
            headers=self.headers,
            json={"name": "Front Entrance Feed", "source": "0", "zone": "Entrance"},
        )
        self.assertEqual(cam_resp.status_code, 201)
        cam = cam_resp.json()
        cam_id = cam["id"]

        # Create an incident on this camera
        inc_create = self.client.post(
            "/api/incidents",
            headers=self.headers,
            json={
                "title": "Perimeter Verification Check",
                "description": "Manual operator incident for audit traceability",
                "severity": "Medium",
                "camera_ids": [cam_id],
                "status": "Needs review",
            },
        )
        self.assertEqual(inc_create.status_code, 201)
        inc = inc_create.json()

        # Check incident metadata
        self.assertEqual(inc["camera_id"], cam_id)
        self.assertEqual(inc["camera_name"], "Front Entrance Feed")
        self.assertIn("T", inc["created_at"])  # ISO-8601 timestamp

        # Check alert list
        alt_list_resp = self.client.get("/api/alerts", headers=self.headers)
        self.assertEqual(alt_list_resp.status_code, 200)
        alerts = alt_list_resp.json()["data"]
        matching = [a for a in alerts if a["camera_id"] == cam_id]
        self.assertGreaterEqual(len(matching), 1)
        alert = matching[0]

        self.assertEqual(alert["camera_id"], cam_id)
        self.assertEqual(alert["camera_name"], "Front Entrance Feed")
        self.assertIn("T", alert["timestamp"])  # ISO timestamp
        self.assertIn("incident_id", alert)
        self.assertEqual(alert["incident_id"], inc["id"])

        # Check individual alert endpoint
        single_alt_resp = self.client.get(f"/api/alerts/{alert['id']}", headers=self.headers)
        self.assertEqual(single_alt_resp.status_code, 200)
        single_alt = single_alt_resp.json()
        self.assertEqual(single_alt["camera_id"], cam_id)
        self.assertEqual(single_alt["camera_name"], "Front Entrance Feed")
        self.assertEqual(single_alt["incident_id"], inc["id"])

    def test_detect_image_and_video_registered(self):
        # 1. Unauthenticated requests must return 401 Unauthorized
        unauth_img = self.client.post(
            "/api/detect/image",
            files={"file": ("test.jpg", b"", "image/jpeg")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(unauth_img.status_code, 401)

        unauth_vid = self.client.post(
            "/api/detect/video",
            files={"file": ("test.mp4", b"", "video/mp4")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(unauth_vid.status_code, 401)

        # 2. Authenticated empty uploads return 400 Bad Request
        resp_img = self.client.post(
            "/api/detect/image",
            headers=self.headers,
            files={"file": ("test.jpg", b"", "image/jpeg")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp_img.status_code, 400)

        resp_vid = self.client.post(
            "/api/detect/video",
            headers=self.headers,
            files={"file": ("test.mp4", b"", "video/mp4")},
            data={"camera_id": "test_cam"},
        )
        self.assertEqual(resp_vid.status_code, 400)

    def test_websocket_endpoint(self):
        with self.client.websocket_connect(f"/ws?token={self.token}") as ws:
            greeting = ws.receive_json()
            self.assertIn(greeting.get("type"), ("system", "hello"))


if __name__ == "__main__":
    unittest.main()
