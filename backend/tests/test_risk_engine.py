"""Unit and Integration Tests for Risk Classification Engine, Training Pipeline,
FastAPI REST Endpoints, and WebSocket Hub.
"""

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

# Ensure backend directory is in sys.path
import sys
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from auth_core import Permission
from camera_worker import CameraManager
from product_store import Store
from risk_engine import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_NAMES,
    RISK_LEVELS,
    RiskEngine,
    RiskFeatures,
    determine_event_label,
)
from train_risk_model import generate_synthetic_dataset, train
from ws_hub import Hub

try:
    from fastapi.testclient import TestClient
    from app import app, services
    FASTAPI_CLIENT_OK = True
except Exception:
    FASTAPI_CLIENT_OK = False


class TestRiskFeatures(unittest.TestCase):
    """Test 9-dimensional surveillance feature vector contracts."""

    def test_feature_vector_dimensions_and_clipping(self):
        feat = RiskFeatures(
            violence_probability=1.5,       # Should clip to 1.0
            abnormal_activity_score=-0.2,   # Should clip to 0.0
            fall_detected=1,
            pose_distortion_score=0.85,
            movement_velocity_max=18.5,
            movement_acceleration_max=12.0,
            person_count=3,
            event_duration_seconds=15.0,
            tracking_interaction_count=4,
        )
        self.assertEqual(feat.violence_probability, 1.0)
        self.assertEqual(feat.abnormal_activity_score, 0.0)
        self.assertEqual(feat.fall_detected, 1)

        vec = feat.to_vector()
        self.assertIsInstance(vec, np.ndarray)
        self.assertEqual(vec.shape, (9,))
        self.assertEqual(len(FEATURE_NAMES), 9)

    def test_feature_serialization_round_trip(self):
        feat = RiskFeatures(
            violence_probability=0.75,
            abnormal_activity_score=0.60,
            fall_detected=0,
            pose_distortion_score=0.40,
            movement_velocity_max=10.0,
            movement_acceleration_max=5.0,
            person_count=2,
            event_duration_seconds=8.0,
            tracking_interaction_count=1,
        )
        d = feat.to_dict()
        self.assertIn("violence_probability", d)
        self.assertIn("tracking_interaction_count", d)

        restored = RiskFeatures.from_dict(d)
        np.testing.assert_array_almost_equal(feat.to_vector(), restored.to_vector())

    def test_from_cv_result_extraction(self):
        # Mock detection result with pose and movement
        mock_pose = {"fall_indicator": 0.82, "is_fall": True}
        mock_mov = {"velocity": 14.5, "acceleration": 9.2}
        mock_det1 = SimpleNamespace(
            bbox=(50.0, 50.0, 100.0, 150.0),
            confidence=0.92,
            pose=mock_pose,
            movement=mock_mov,
        )
        mock_det2 = SimpleNamespace(
            bbox=(80.0, 60.0, 130.0, 160.0),  # Close proximity < 120px
            confidence=0.88,
            pose=None,
            movement=None,
        )
        mock_result = SimpleNamespace(
            violence_probability=0.85,
            abnormal_activity_score=0.78,
            fall_alert=True,
            detections=[mock_det1, mock_det2],
            person_count=2,
        )

        extracted = RiskFeatures.from_cv_result(mock_result, event_duration=12.5)
        self.assertAlmostEqual(extracted.violence_probability, 0.85)
        self.assertAlmostEqual(extracted.abnormal_activity_score, 0.78)
        self.assertEqual(extracted.fall_detected, 1)
        self.assertAlmostEqual(extracted.pose_distortion_score, 0.82)
        self.assertAlmostEqual(extracted.movement_velocity_max, 14.5)
        self.assertAlmostEqual(extracted.movement_acceleration_max, 9.2)
        self.assertEqual(extracted.person_count, 2)
        self.assertEqual(extracted.tracking_interaction_count, 1)

    def test_surveillance_9d_feature_vector_aliases(self):
        feat = RiskFeatures.from_dict({
            "person_count": 4,
            "motion_intensity": 18.2,
            "iou_overlap": 3,
            "pose_asymmetry": 0.72,
            "optical_flow_mag": 0.85,
            "dwell_time": 25.0,
            "loitering_score": 0.65,
            "night_flag": 1.0,
            "zone_sensitivity": 1.5,
        })
        self.assertEqual(feat.person_count, 4)
        self.assertEqual(feat.motion_intensity, 18.2)
        self.assertEqual(feat.movement_velocity_max, 18.2)
        self.assertEqual(feat.iou_overlap, 3)
        self.assertEqual(feat.tracking_interaction_count, 3)
        self.assertEqual(feat.pose_asymmetry, 0.72)
        self.assertEqual(feat.pose_distortion_score, 0.72)
        self.assertEqual(feat.optical_flow_mag, 0.85)
        self.assertEqual(feat.violence_probability, 0.85)
        self.assertEqual(feat.dwell_time, 25.0)
        self.assertEqual(feat.event_duration_seconds, 25.0)
        self.assertEqual(feat.loitering_score, 0.65)
        self.assertEqual(feat.abnormal_activity_score, 0.65)
        self.assertEqual(feat.night_flag, 1.0)
        self.assertEqual(feat.zone_sensitivity, 1.5)


class TestRiskEngineClassification(unittest.TestCase):
    """Test multi-class inference, output contracts, and human verification enforcement."""

    def setUp(self):
        self.engine = RiskEngine(model_path=DEFAULT_MODEL_PATH, allow_untrained_fallback=True)

    def test_trained_model_status_tracking(self):
        # Model was trained by train_risk_model.py
        self.assertTrue(self.engine.is_trained)
        self.assertIn(self.engine.model_type, ("xgboost", "gradient_boosting"))

    def test_untrained_model_raises_or_marks_untrained(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            empty_path = Path(tmp_dir) / "non_existent.joblib"
            # Strict mode: raise error
            strict_engine = RiskEngine(model_path=empty_path, allow_untrained_fallback=False)
            self.assertFalse(strict_engine.is_trained)
            with self.assertRaises(RuntimeError):
                strict_engine.classify(RiskFeatures())

            # Fallback mode: marked clearly
            fallback_engine = RiskEngine(model_path=empty_path, allow_untrained_fallback=True)
            self.assertFalse(fallback_engine.is_trained)
            res = fallback_engine.classify(RiskFeatures())
            self.assertFalse(res.get("_is_trained", True))

    def test_structured_output_contract_format(self):
        feat = RiskFeatures(
            violence_probability=0.88,
            abnormal_activity_score=0.80,
            person_count=3,
            tracking_interaction_count=4,
            movement_velocity_max=16.0,
            movement_acceleration_max=12.0,
        )
        res = self.engine.classify(feat)

        # Assert mandatory keys
        self.assertIn("event", res)
        self.assertIn("risk_level", res)
        self.assertIn("confidence", res)
        self.assertIn("person_count", res)
        self.assertIn("action", res)
        self.assertIn("human_verification", res)
        self.assertIn("contributing_models", res)

        # Assert types and bounds
        self.assertIn(res["risk_level"], RISK_LEVELS)
        self.assertIn(res["action"], ("MONITOR", "LOG", "SEND_ALERT", "ESCALATE"))
        self.assertIsInstance(res["human_verification"], bool)
        self.assertIsInstance(res["confidence"], float)
        self.assertIsInstance(res["contributing_models"], list)
        self.assertTrue(len(res["contributing_models"]) > 0)
        self.assertTrue(0.0 <= res["confidence"] <= 1.0)
        self.assertEqual(res["person_count"], 3)

    def test_mandatory_human_verification_on_emergency_escalation(self):
        # Critical feature vector
        crit_feat = RiskFeatures(
            violence_probability=0.95,
            abnormal_activity_score=0.92,
            movement_velocity_max=24.0,
            movement_acceleration_max=20.0,
            person_count=5,
            tracking_interaction_count=8,
            event_duration_seconds=45.0,
        )
        crit_res = self.engine.classify(crit_feat)
        self.assertEqual(crit_res["risk_level"], "CRITICAL")
        self.assertEqual(crit_res["action"], "ESCALATE")
        # Rule: Always flag human_verification: true before emergency escalation
        self.assertTrue(crit_res["human_verification"])

    def test_low_risk_routine_action(self):
        low_feat = RiskFeatures(
            violence_probability=0.02,
            abnormal_activity_score=0.05,
            movement_velocity_max=1.5,
            movement_acceleration_max=0.8,
            person_count=1,
            tracking_interaction_count=0,
            event_duration_seconds=4.0,
        )
        low_res = self.engine.classify(low_feat)
        self.assertEqual(low_res["risk_level"], "LOW")
        self.assertEqual(low_res["action"], "MONITOR")
        self.assertFalse(low_res["human_verification"])

    def test_event_label_inference(self):
        # Multi-person with spatial interaction correctly identifies potential violence
        v_feat = RiskFeatures(violence_probability=0.75, person_count=2, tracking_interaction_count=1)
        self.assertEqual(determine_event_label(v_feat, "HIGH"), "Potential Physical Violence")

        # Single person with elevated violence probability can NEVER be labeled physical violence
        single_feat = RiskFeatures(violence_probability=0.75, person_count=1, tracking_interaction_count=0)
        self.assertNotEqual(determine_event_label(single_feat, "HIGH"), "Potential Physical Violence")
        self.assertEqual(determine_event_label(single_feat, "HIGH"), "Abnormal Motion / Suspicious Behavior")

        fall_feat = RiskFeatures(fall_detected=1, pose_distortion_score=0.8)
        self.assertEqual(determine_event_label(fall_feat, "HIGH"), "Sudden Fall / Medical Distress")

    def test_single_person_webcam_cannot_trigger_violence_or_critical(self):
        # User sitting at webcam with quick hand gestures (optical flow spike)
        webcam_sitting = RiskFeatures(
            violence_probability=0.60,
            abnormal_activity_score=0.15,
            movement_velocity_max=8.0,
            movement_acceleration_max=6.0,
            person_count=1,
            tracking_interaction_count=0,
            event_duration_seconds=5.0,
        )
        res = self.engine.classify(webcam_sitting)
        self.assertNotEqual(res["risk_level"], "CRITICAL")
        self.assertNotIn("violence", res["event"].lower())
        self.assertIn(res["event"], ("Abnormal Motion / Suspicious Behavior", "Routine Surveillance / Normal Activity", "Suspicious Activity / Loitering"))

    def test_loitering_cannot_trigger_physical_violence(self):
        loitering_feat = RiskFeatures(
            violence_probability=0.20,
            abnormal_activity_score=0.70,
            movement_velocity_max=2.0,
            person_count=1,
            tracking_interaction_count=0,
            event_duration_seconds=60.0,
        )
        res = self.engine.classify(loitering_feat)
        self.assertNotIn("violence", res["event"].lower())
        self.assertIn(res["event"], ("Suspicious Activity / Loitering", "Abnormal Motion / Suspicious Behavior"))


class TestTrainingPipeline(unittest.TestCase):
    """Test training pipeline data generation, model fitting, and persistence."""

    def test_synthetic_data_generation_balance(self):
        X, y = generate_synthetic_dataset(n_samples_per_class=50, random_seed=123)
        self.assertEqual(len(X), 200)
        self.assertEqual(X.shape[1], 9)
        unique_classes, counts = np.unique(y, return_counts=True)
        self.assertEqual(len(unique_classes), 4)
        for count in counts:
            self.assertEqual(count, 50)

    def test_model_training_and_metadata_persistence(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_p = Path(tmp_dir) / "test_model.joblib"
            meta_p = Path(tmp_dir) / "test_meta.json"

            meta = train(save_path=model_p, metadata_path=meta_p, random_seed=42)
            self.assertTrue(model_p.is_file())
            self.assertTrue(meta_p.is_file())
            self.assertTrue(meta["is_trained"])
            self.assertGreater(meta["accuracy"], 0.85)

            # Test loading into a new RiskEngine
            loaded_engine = RiskEngine(model_path=model_p)
            self.assertTrue(loaded_engine.is_trained)
            test_out = loaded_engine.classify(RiskFeatures(violence_probability=0.85, abnormal_activity_score=0.8))
            self.assertIn(test_out["risk_level"], ("HIGH", "CRITICAL"))


class TestWebSocketHubChannels(unittest.IsolatedAsyncioTestCase):
    """Test channel subscription and filtering per docs/websocket-protocol.md."""

    async def test_channel_specific_delivery(self):
        hub = Hub()
        hub.bind_loop(asyncio.get_running_loop())

        # Client A: alerts only
        cid_a, queue_a = hub.subscribe(channels=["alerts"])
        # Client B: camera:cam_north only
        cid_b, queue_b = hub.subscribe(channels=["camera:cam_north"])
        # Client C: wildcard
        cid_c, queue_c = hub.subscribe(channels=["*"])

        # Broadcast 1: Alert on cam_north
        alert_msg = {
            "type": "alert",
            "channel": "alerts",
            "camera_id": "cam_north",
            "payload": {"id": "alt_01", "message": "Test Alert"},
        }
        hub.publish(alert_msg)
        await asyncio.sleep(0.01)

        # All three should receive it
        self.assertFalse(queue_a.empty())
        self.assertFalse(queue_b.empty())
        self.assertFalse(queue_c.empty())
        queue_a.get_nowait()
        queue_b.get_nowait()
        queue_c.get_nowait()

        # Broadcast 2: Detection on cam_south
        det_msg = {
            "type": "detection",
            "channel": "detections",
            "camera_id": "cam_south",
            "payload": {"id": "det_02"},
        }
        hub.publish(det_msg)
        await asyncio.sleep(0.01)

        # Only Client C (wildcard) should receive it
        self.assertTrue(queue_a.empty())
        self.assertTrue(queue_b.empty())
        self.assertFalse(queue_c.empty())

    async def test_dynamic_channel_subscription(self):
        hub = Hub()
        hub.bind_loop(asyncio.get_running_loop())
        cid, queue = hub.subscribe(channels=["alerts"])
        self.assertEqual(hub.get_channels(cid), {"alerts"})

        hub.add_channels(cid, ["detections", "cameras:status"])
        self.assertIn("detections", hub.get_channels(cid))

        hub.remove_channels(cid, ["alerts"])
        self.assertNotIn("alerts", hub.get_channels(cid))


@unittest.skipUnless(FASTAPI_CLIENT_OK, "FastAPI TestClient not available")
class TestFastApiEndpoints(unittest.TestCase):
    """Test new and enhanced endpoints against docs/api-contracts.yaml."""

    @classmethod
    def setUpClass(cls):
        from tests.support import StoreFixture
        cls.fx = StoreFixture()
        services.store = cls.fx.store
        services.manager = CameraManager(
            services.store, None, services.hub.publish
        )

        # Create admin user
        user = services.store.create_user("admin_user", "AdminPass-123", "admin")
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

    def test_auth_me(self):
        resp = self.client.get("/api/auth/me", headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["username"], "admin_user")
        self.assertEqual(data["role"], "admin")

    def test_camera_crud_and_snapshot(self):
        # Create camera
        cam_resp = self.client.post(
            "/api/cameras",
            headers=self.headers,
            json={"name": "Gate Camera", "source": "0", "zone": "North Zone"},
        )
        self.assertEqual(cam_resp.status_code, 201)
        cam = cam_resp.json()
        cam_id = cam["id"]
        self.assertEqual(cam["name"], "Gate Camera")

        # Get camera
        get_resp = self.client.get(f"/api/cameras/{cam_id}", headers=self.headers)
        self.assertEqual(get_resp.status_code, 200)

        # Update camera (PUT and PATCH)
        put_resp = self.client.put(
            f"/api/cameras/{cam_id}",
            headers=self.headers,
            json={"name": "Gate Camera Updated", "zone": "Main Entrance"},
        )
        self.assertEqual(put_resp.status_code, 200)
        self.assertEqual(put_resp.json()["name"], "Gate Camera Updated")

        # Snapshot endpoint exists (may return 503 if no device, but route is verified)
        snap_resp = self.client.get(f"/api/cameras/{cam_id}/snapshot", headers=self.headers)
        self.assertIn(snap_resp.status_code, (200, 503))

    def test_alerts_list_and_status_update(self):
        # Create an incident to generate an alert
        inc = services.store.create_manual_incident(
            title="Boundary Breach", camera_id="cam_01", severity="High"
        )
        alt_id = f"alt_{inc['id']}"

        # GET /api/alerts
        alerts_resp = self.client.get("/api/alerts", headers=self.headers)
        self.assertEqual(alerts_resp.status_code, 200)
        alerts_data = alerts_resp.json()
        self.assertIn("data", alerts_data)
        self.assertIn("total", alerts_data)
        self.assertGreater(alerts_data["total"], 0)

        # GET /api/alerts/{id}
        alt_resp = self.client.get(f"/api/alerts/{alt_id}", headers=self.headers)
        self.assertEqual(alt_resp.status_code, 200)
        self.assertEqual(alt_resp.json()["id"], alt_id)

        # PATCH /api/alerts/{id}/status
        patch_resp = self.client.patch(
            f"/api/alerts/{alt_id}/status",
            headers=self.headers,
            json={"status": "acknowledged", "note": "Guard dispatched"},
        )
        self.assertEqual(patch_resp.status_code, 200)
        self.assertEqual(patch_resp.json()["status"], "acknowledged")

    def test_incidents_create_and_events(self):
        # POST /api/incidents
        create_resp = self.client.post(
            "/api/incidents",
            headers=self.headers,
            json={
                "title": "Critical Perimeter Anomaly",
                "description": "Suspicious group loitering near fence",
                "severity": "High",
                "camera_ids": ["cam_01"],
            },
        )
        self.assertEqual(create_resp.status_code, 201)
        inc_id = create_resp.json()["id"]

        # POST /api/incidents/{id}/events
        event_resp = self.client.post(
            f"/api/incidents/{inc_id}/events",
            headers=self.headers,
            json={"type": "note", "description": "Operator confirmed visual contact"},
        )
        self.assertEqual(event_resp.status_code, 200)

    def test_analytics_endpoints(self):
        # GET /api/analytics/summary
        sum_resp = self.client.get("/api/analytics/summary", headers=self.headers)
        self.assertEqual(sum_resp.status_code, 200)
        summary = sum_resp.json()
        self.assertIn("total_cameras", summary)
        self.assertIn("alerts_by_severity", summary)

        # GET /api/analytics/trends
        trends_resp = self.client.get("/api/analytics/trends", headers=self.headers)
        self.assertEqual(trends_resp.status_code, 200)
        trends = trends_resp.json()
        self.assertIn("interval", trends)
        self.assertIn("data", trends)

    def test_settings_get_and_put(self):
        # GET /api/settings
        get_resp = self.client.get("/api/settings", headers=self.headers)
        self.assertEqual(get_resp.status_code, 200)
        settings_data = get_resp.json()
        self.assertIn("alert_retention_days", settings_data)

        # PUT /api/settings
        put_resp = self.client.put(
            "/api/settings",
            headers=self.headers,
            json={
                "alert_retention_days": 120,
                "detection_confidence_threshold": 0.80,
                "notification_email": "ops-lead@suraksha-netra.gov.in",
            },
        )
        self.assertEqual(put_resp.status_code, 200)
        updated = put_resp.json()
        self.assertEqual(updated["alert_retention_days"], 120)
        self.assertEqual(updated["notification_email"], "ops-lead@suraksha-netra.gov.in")

    def test_v1_api_alias(self):
        # Verify /api/v1 prefix functions identically
        v1_resp = self.client.get("/api/v1/settings", headers=self.headers)
        self.assertEqual(v1_resp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
