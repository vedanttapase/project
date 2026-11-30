"""Comprehensive False-Alert Regression Test Suite for SURAKSHA NETRA.

Covers:
- Test 1: Normal sitting in front of laptop webcam (person_count=1, velocity=1.5, interaction=0, optical_flow normal).
          Must evaluate to LOW risk, MONITOR action, and MUST NOT generate any physical_violence event or incident.
- Test 2: Rapid hand movement / shifting in chair (person_count=1, velocity=18.0 px/frame, interaction=0).
          Must NOT produce physical_violence.
- Test 3: Optical flow transient noise on single person (person_count=1, optical flow burst).
          Must NOT produce physical_violence.
- Test 4: Loitering (person_count=1, dwelling, abnormal_score=0.6).
          Must create loitering or abnormal_activity, NEVER physical_violence.
- Test 5: Genuine multi-person altercation (person_count=2+, high velocity, high interaction, violence_prob=0.85).
          Verifies that genuine violence detection is NOT broken and properly triggers HIGH/CRITICAL incident
          with mandatory human verification.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Ensure backend root is in sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from event_engine import TrackObservation
from event_pipeline import CameraEventPipeline
from risk_engine import RiskEngine, RiskFeatures
from support import StoreFixture


def dummy_frame(value=100) -> np.ndarray:
    """Generate a real BGR frame for pipeline processing."""
    img = np.full((240, 320, 3), value, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (80, 80), (0, 255, 0), 2)
    return img


def make_track(track_id: int, x: float = 160.0, y: float = 120.0) -> TrackObservation:
    """Create a track observation with a foot point."""
    return TrackObservation(track_id, (x - 20, y - 60, x + 20, y), 0.95)


class TestFalseAlertRegression(unittest.TestCase):
    """Rigorous false-alert regression tests across RiskEngine and CameraEventPipeline."""

    def setUp(self):
        self.fx = StoreFixture()
        self.store = self.fx.store
        self.cam_id = self.store.add_camera("Test Webcam", "rtsp://localhost/test")["id"]
        self.risk_engine = RiskEngine()
        self.pipeline = CameraEventPipeline(self.store, self.cam_id)
        # Point the pipeline's risk_engine to our instance
        self.pipeline.risk_engine = self.risk_engine

    def tearDown(self):
        self.fx.close()

    # -------------------------------------------------------------------------
    # Test 1: Normal sitting in front of laptop webcam
    # -------------------------------------------------------------------------
    def test_01_normal_sitting_webcam_evaluates_to_low_risk_no_violence(self):
        """User sitting normally in front of laptop webcam must evaluate to LOW risk,
        MONITOR action, and MUST NOT generate any physical_violence event or incident."""
        features = RiskFeatures(
            violence_probability=0.0,
            abnormal_activity_score=0.05,
            fall_detected=0,
            pose_distortion_score=0.0,
            movement_velocity_max=1.5,
            movement_acceleration_max=0.8,
            person_count=1,
            event_duration_seconds=10.0,
            tracking_interaction_count=0,
        )

        # 1. Direct RiskEngine classification check
        risk = self.risk_engine.classify(features)
        self.assertEqual(risk["risk_level"], "LOW", f"Expected LOW risk for normal sitting, got {risk['risk_level']}")
        self.assertEqual(risk["action"], "MONITOR", f"Expected MONITOR action, got {risk['action']}")
        self.assertFalse(risk["human_verification"], "Normal sitting must not mandate emergency verification")
        self.assertNotIn("violence", risk["event"].lower(), "Normal sitting must never have violence in event title")
        self.assertIn("routine", risk["event"].lower(), "Normal sitting should be classified as routine/normal")

        # 2. Pipeline processing check: must not trigger any incidents
        frame = dummy_frame()
        tracks = [make_track(1)]
        created = self.pipeline.process(
            frame,
            tracks,
            timestamp=100.0,
            inference_result=features.to_dict(),
        )

        self.assertEqual(len(created), 0, f"Normal sitting must produce 0 incidents, produced: {created}")
        self.assertEqual(len(self.store.list_incidents()), 0, "No incident must be recorded in the store")

    # -------------------------------------------------------------------------
    # Test 2: Rapid hand movement / shifting in chair
    # -------------------------------------------------------------------------
    def test_02_rapid_hand_movement_does_not_produce_physical_violence(self):
        """Rapid hand gesture, reaching, or shifting in chair (single person, high velocity)
        must NEVER produce a physical_violence alert."""
        features = RiskFeatures(
            violence_probability=0.08,
            abnormal_activity_score=0.15,
            fall_detected=0,
            pose_distortion_score=0.10,
            movement_velocity_max=18.0,  # Rapid movement in chair
            movement_acceleration_max=12.0,
            person_count=1,
            event_duration_seconds=2.0,
            tracking_interaction_count=0,
        )

        # 1. Direct RiskEngine classification check
        risk = self.risk_engine.classify(features)
        self.assertIn(risk["risk_level"], ("LOW", "MEDIUM"), f"Rapid hand movement should be LOW or MEDIUM, got {risk['risk_level']}")
        self.assertNotEqual(risk["risk_level"], "CRITICAL", "Rapid hand movement must never be CRITICAL")
        self.assertNotIn("violence", risk["event"].lower(), "Single-person rapid gesture must not trigger violence title")

        # 2. Pipeline processing check: must NOT produce physical_violence
        frame = dummy_frame()
        tracks = [make_track(1)]
        created = self.pipeline.process(
            frame,
            tracks,
            timestamp=101.0,
            inference_result=features.to_dict(),
        )

        # Ensure no incident with type 'physical_violence' was created
        for inc in created:
            self.assertNotEqual(inc["type"], "physical_violence", "Single person hand movement must not create physical_violence incident")

    # -------------------------------------------------------------------------
    # Test 3: Optical flow transient noise on single person
    # -------------------------------------------------------------------------
    def test_03_optical_flow_transient_noise_does_not_produce_physical_violence(self):
        """Lighting change or optical flow motion burst on a single person
        must NOT trigger physical_violence."""
        features = RiskFeatures(
            violence_probability=0.25,      # Transient burst from Farneback flow
            abnormal_activity_score=0.35,
            fall_detected=0,
            pose_distortion_score=0.05,
            movement_velocity_max=7.5,
            movement_acceleration_max=4.0,
            person_count=1,                 # Single person webcam
            event_duration_seconds=1.5,
            tracking_interaction_count=0,
        )

        # 1. RiskEngine classification check
        risk = self.risk_engine.classify(features)
        self.assertIn(risk["risk_level"], ("LOW", "MEDIUM"), f"Optical flow burst on single person must not be HIGH/CRITICAL, got {risk['risk_level']}")
        self.assertNotIn("violence", risk["event"].lower(), "Optical flow noise on single person must not produce violence title")

        # 2. Pipeline processing check
        frame = dummy_frame()
        tracks = [make_track(1)]
        created = self.pipeline.process(
            frame,
            tracks,
            timestamp=102.0,
            inference_result=features.to_dict(),
        )

        for inc in created:
            self.assertNotEqual(inc["type"], "physical_violence", "Optical flow burst must never produce physical_violence incident")

    # -------------------------------------------------------------------------
    # Test 4: Loitering / dwelling (person_count=1, dwelling, abnormal_score=0.6)
    # -------------------------------------------------------------------------
    def test_04_loitering_dwelling_produces_loitering_never_physical_violence(self):
        """Loitering or dwelling in restricted zone (person_count=1, abnormal_score=0.6)
        must produce loitering / abnormal_activity, NEVER physical_violence."""
        features = RiskFeatures(
            violence_probability=0.0,
            abnormal_activity_score=0.60,   # Elevated abnormal activity from dwelling
            fall_detected=0,
            pose_distortion_score=0.0,
            movement_velocity_max=0.5,
            movement_acceleration_max=0.2,
            person_count=1,
            event_duration_seconds=120.0,   # Long dwelling duration
            tracking_interaction_count=0,
        )

        # 1. RiskEngine classification check
        risk = self.risk_engine.classify(features)
        self.assertNotIn("violence", risk["event"].lower(), "Loitering must never produce violence in event title")

        # 2. Pipeline processing check (sustained over consecutive frames)
        frame = dummy_frame()
        tracks = [make_track(1)]
        created = []
        for t in (103.0, 103.1, 103.2, 103.3):
            res = self.pipeline.process(
                frame,
                tracks,
                timestamp=t,
                inference_result=features.to_dict(),
            )
            created.extend(res)

        for inc in created:
            self.assertNotEqual(inc["type"], "physical_violence", "Loitering must never be classified as physical_violence")
            self.assertIn(inc["type"], ("abnormal_activity", "loitering"), f"Expected loitering/abnormal incident, got {inc['type']}")

    # -------------------------------------------------------------------------
    # Test 5: Genuine multi-person altercation
    # -------------------------------------------------------------------------
    def test_05_genuine_multi_person_altercation_triggers_high_critical_incident(self):
        """Genuine multi-person altercation (person_count=2+, high velocity, high interaction,
        violence_prob=0.85) properly triggers HIGH/CRITICAL incident with mandatory human verification."""
        features = RiskFeatures(
            violence_probability=0.85,          # High violence probability
            abnormal_activity_score=0.75,
            fall_detected=0,
            pose_distortion_score=0.45,
            movement_velocity_max=24.0,         # High speed altercation
            movement_acceleration_max=18.0,
            person_count=3,                     # Multiple persons involved
            event_duration_seconds=6.0,
            tracking_interaction_count=5,       # High physical interaction
        )

        # 1. RiskEngine classification check
        risk = self.risk_engine.classify(features)
        self.assertIn(risk["risk_level"], ("HIGH", "CRITICAL"), f"Genuine altercation must be HIGH or CRITICAL, got {risk['risk_level']}")
        self.assertIn(risk["action"], ("SEND_ALERT", "ESCALATE"), f"Genuine altercation action must be SEND_ALERT or ESCALATE, got {risk['action']}")
        self.assertTrue(risk["human_verification"], "Elevated threats MUST enforce human_verification: True")
        self.assertIn("violence", risk["event"].lower(), f"Expected violence in event title, got {risk['event']}")

        # 2. Pipeline processing check: must generate high/critical incident when sustained across consecutive frames
        frame = dummy_frame()
        tracks = [make_track(1, 100, 100), make_track(2, 110, 105), make_track(3, 115, 110)]
        created = []
        for t in (104.0, 104.1, 104.2):
            res = self.pipeline.process(
                frame,
                tracks,
                timestamp=t,
                inference_result=features.to_dict(),
            )
            created.extend(res)

        self.assertGreaterEqual(len(created), 1, "Genuine altercation must generate at least 1 incident")
        inc = created[0]
        self.assertEqual(inc["type"], "physical_violence", f"Expected type 'physical_violence', got {inc['type']}")
        self.assertIn(inc["severity"], ("High", "Critical"), f"Expected High or Critical severity, got {inc['severity']}")

        # Verify details
        details = inc["events"][0]["details"]
        self.assertTrue(details["human_verification"], "Human verification flag must be present in incident details")
        self.assertGreaterEqual(details["person_count"], 2, "Incident must reflect multi-person count")

    # -------------------------------------------------------------------------
    # Test 6: Genuine single-target / merged-box violent altercation (Requirement 4)
    # -------------------------------------------------------------------------
    def test_06_genuine_corroborated_single_target_violence_is_preserved(self):
        """When YOLO merges grappling fighters into 1 bounding box (person_count=1),
        corroborated violent metrics (high velocity + violent acceleration + pose distortion +
        high abnormal score + violence prob >= 0.70) MUST properly trigger physical_violence."""
        features = RiskFeatures(
            violence_probability=0.85,
            abnormal_activity_score=0.70,
            fall_detected=0,
            pose_distortion_score=0.60,
            movement_velocity_max=22.0,
            movement_acceleration_max=16.0,
            person_count=1,
            event_duration_seconds=3.0,
            tracking_interaction_count=0,
        )

        risk = self.risk_engine.classify(features)
        self.assertIn(risk["risk_level"], ("HIGH", "CRITICAL"), f"Expected HIGH/CRITICAL for corroborated altercation, got {risk['risk_level']}")
        self.assertIn("violence", risk["event"].lower(), f"Expected violence in event title, got {risk['event']}")
        self.assertTrue(risk["human_verification"], "Elevated threats must mandate human verification")

        # Sustained pipeline processing check
        frame = dummy_frame()
        tracks = [make_track(1, 100, 100)]
        created = []
        for t in (105.0, 105.1, 105.2):
            res = self.pipeline.process(
                frame,
                tracks,
                timestamp=t,
                inference_result=features.to_dict(),
            )
            created.extend(res)

        self.assertGreaterEqual(len(created), 1, "Corroborated altercation must generate incident")
        self.assertEqual(created[0]["type"], "physical_violence")
        self.assertIn(created[0]["severity"], ("High", "Critical"))

    # -------------------------------------------------------------------------
    # Test 7: Experimental XGBoost cannot independently trigger CRITICAL (Requirement 2)
    # -------------------------------------------------------------------------
    def test_07_experimental_xgboost_cannot_independently_trigger_critical(self):
        """Experimental XGBoost predictions must never independently trigger a CRITICAL alert
        without corroborating physical ground-truth indicators."""
        # Uncorroborated features (e.g. 2 standing persons with low velocity, zero contact, low violence)
        features = RiskFeatures(
            violence_probability=0.15,
            abnormal_activity_score=0.20,
            fall_detected=0,
            pose_distortion_score=0.10,
            movement_velocity_max=2.0,
            movement_acceleration_max=1.0,
            person_count=2,
            event_duration_seconds=5.0,
            tracking_interaction_count=0,
        )

        # Force the underlying model prediction to simulate an uncorroborated CRITICAL prediction
        class FakeCriticalModel:
            def predict_proba(self, X):
                # Returns high probability for CRITICAL (index 3)
                return np.array([[0.05, 0.05, 0.10, 0.80]], dtype=np.float32)

        engine = RiskEngine()
        engine.model = FakeCriticalModel()
        engine.is_trained = True
        engine.model_status = "experimental/baseline"
        engine.classes = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

        risk = engine.classify(features)
        # Must be capped at HIGH because physical indicators do not corroborate an emergency
        self.assertNotEqual(risk["risk_level"], "CRITICAL", "Experimental XGBoost must not independently trigger CRITICAL")
        self.assertEqual(risk["risk_level"], "HIGH", f"Expected capped HIGH risk, got {risk['risk_level']}")
        self.assertTrue(risk["human_verification"], "Must enforce human verification")


if __name__ == "__main__":
    unittest.main()
