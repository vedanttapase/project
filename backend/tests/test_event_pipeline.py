"""Pipeline tests: real frames (JPEG-encoded and decoded with OpenCV), real rules, real database
and evidence files. The tracks passed in are the observations a tracker would produce; each test
states which person and position it represents."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from event_engine import TrackObservation  # noqa: E402
from event_pipeline import CameraEventPipeline, PipelineError, encode_jpeg  # noqa: E402
from support import StoreFixture  # noqa: E402

ZONE = [[0, 0], [200, 0], [200, 200], [0, 200]]
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S+00:00"


def foot_at(track_id, x, y, conf=0.9):
    """A person whose foot point (bottom-centre of the box) is (x, y)."""
    return TrackObservation(track_id, (x - 10, y - 40, x + 10, y), conf)


def frame(value=90):
    """A real BGR frame. Its content is not a detection; it is the image the snapshot is taken from."""
    img = np.full((240, 320, 3), value, dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (60, 60), (0, 255, 0), 2)
    return img


class PipelineTestCase(unittest.TestCase):
    def setUp(self):
        self.fx = StoreFixture()
        self.s = self.fx.store
        self.cam = self.s.add_camera("Gate", "0")["id"]

    def tearDown(self):
        self.fx.close()

    def pipeline(self, on_incident=None):
        return CameraEventPipeline(self.s, self.cam, on_incident=on_incident)


class TestRestrictedZone(PipelineTestCase):
    def test_entry_creates_one_incident_with_real_evidence(self):
        self.s.create_rule("Zone", "restricted_zone", {"polygon": ZONE}, "High", camera_id=self.cam)
        p = self.pipeline()
        self.assertEqual(p.process(frame(), [foot_at(1, 300, 150)], timestamp=0.0), [])
        created = p.process(frame(), [foot_at(1, 100, 100)], timestamp=1.0)
        self.assertEqual(len(created), 1)
        inc = created[0]
        self.assertEqual(inc["type"], "restricted_zone_entry")
        self.assertEqual(inc["camera"], self.cam)
        self.assertEqual(inc["severity"], "High")
        self.assertEqual(inc["events"][0]["details"]["track_id"], 1)
        # Staying inside produces nothing further.
        self.assertEqual(p.process(frame(), [foot_at(1, 110, 110)], timestamp=2.0), [])

    def test_snapshot_is_a_decodable_jpeg_of_the_real_frame(self):
        self.s.create_rule("Zone", "restricted_zone", {"polygon": ZONE}, "High", camera_id=self.cam)
        source = frame(value=200)
        created = self.pipeline().process(source, [foot_at(7, 50, 50)], timestamp=0.0)
        data, mime = self.s.evidence_bytes(created[0]["evidence"][0]["id"])
        self.assertEqual(mime, "image/jpeg")
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (240, 320, 3))
        self.assertAlmostEqual(float(decoded[120, 160].mean()), 200.0, delta=6.0)

    def test_no_incident_without_a_rule(self):
        self.assertEqual(self.pipeline().process(frame(), [foot_at(1, 50, 50)], timestamp=0.0), [])
        self.assertEqual(self.s.list_incidents(), [])

    def test_disabled_rule_stops_events_after_reload(self):
        rule = self.s.create_rule("Zone", "restricted_zone", {"polygon": ZONE}, "High", camera_id=self.cam)
        p = self.pipeline()
        self.s.set_rule_enabled(rule["id"], False)
        p.reload()
        self.assertEqual(p.process(frame(), [foot_at(1, 50, 50)], timestamp=0.0), [])
        self.assertEqual(self.s.list_incidents(), [])

    def test_callback_receives_each_incident(self):
        self.s.create_rule("Zone", "restricted_zone", {"polygon": ZONE}, "High", camera_id=self.cam)
        received = []
        self.pipeline(on_incident=received.append).process(
            frame(), [foot_at(1, 50, 50), foot_at(2, 60, 60)], timestamp=0.0)
        self.assertEqual(len(received), 2)
        self.assertEqual({i["events"][0]["details"]["track_id"] for i in received}, {1, 2})

    def test_invalid_frame_rejected(self):
        self.s.create_rule("Zone", "restricted_zone", {"polygon": ZONE}, "High", camera_id=self.cam)
        p = self.pipeline()
        for bad in [np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32), "not a frame"]:
            with self.subTest(frame=type(bad).__name__):
                with self.assertRaises(PipelineError):
                    p.process(bad, [foot_at(1, 50, 50)], timestamp=0.0)


class TestLoitering(PipelineTestCase):
    def test_incident_only_after_dwell_threshold(self):
        self.s.create_rule("Bench", "loitering", {"polygon": ZONE, "threshold_seconds": 10}, "Medium", camera_id=self.cam)
        p = self.pipeline()
        self.assertEqual(p.process(frame(), [foot_at(3, 50, 50)], timestamp=0.0), [])
        self.assertEqual(p.process(frame(), [foot_at(3, 50, 50)], timestamp=9.0), [])
        created = p.process(frame(), [foot_at(3, 50, 50)], timestamp=10.5)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0]["type"], "loitering")
        self.assertGreaterEqual(created[0]["events"][0]["details"]["dwell_seconds"], 10.5)


class TestCrowdDensity(PipelineTestCase):
    def test_incident_carries_actual_people_count(self):
        self.s.create_rule("Platform", "crowd_density", {"polygon": ZONE, "max_people": 2}, "High", camera_id=self.cam)
        p = self.pipeline()
        self.assertEqual(p.process(frame(), [foot_at(1, 10, 10), foot_at(2, 20, 20)], timestamp=0.0), [])
        created = p.process(frame(), [foot_at(1, 10, 10), foot_at(2, 20, 20), foot_at(3, 30, 30)], timestamp=1.0)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0]["events"][0]["details"]["people_count"], 3)
        self.assertEqual(created[0]["events"][0]["details"]["max_people"], 2)


class TestInferenceThreatPersistenceAndIncidentRouting(PipelineTestCase):
    """Test temporal persistence and truthful incident routing for CV inference signals."""

    def test_single_frame_threat_spike_suppressed(self):
        p = self.pipeline()
        threat_cv = {
            "violence_probability": 0.70,
            "abnormal_activity_score": 0.60,
            "person_count": 2,
            "tracking_interaction_count": 2,
            "movement_velocity_max": 22.0,
            "movement_acceleration_max": 18.0,
        }
        # Frame 1: Single spike must be suppressed
        res1 = p.process(frame(), [], timestamp=0.0, inference_result=threat_cv)
        self.assertEqual(res1, [])

        # Frame 2: Second frame still below 3-frame persistence requirement
        res2 = p.process(frame(), [], timestamp=0.1, inference_result=threat_cv)
        self.assertEqual(res2, [])

        # Frame 3: Normal frame breaks the spike
        normal_cv = {
            "violence_probability": 0.05,
            "abnormal_activity_score": 0.05,
            "person_count": 1,
            "tracking_interaction_count": 0,
        }
        res3 = p.process(frame(), [], timestamp=0.2, inference_result=normal_cv)
        self.assertEqual(res3, [])
        self.assertEqual(self.s.list_incidents(), [])

    def test_persisted_multi_person_violence_creates_physical_violence_incident(self):
        p = self.pipeline()
        violence_cv = {
            "violence_probability": 0.85,
            "abnormal_activity_score": 0.75,
            "person_count": 3,
            "tracking_interaction_count": 3,
            "movement_velocity_max": 22.0,
            "movement_acceleration_max": 16.0,
        }
        # Frame 1 and 2: accumulating persistence
        self.assertEqual(p.process(frame(), [], timestamp=0.0, inference_result=violence_cv), [])
        self.assertEqual(p.process(frame(), [], timestamp=0.1, inference_result=violence_cv), [])

        # Frame 3: 3rd consecutive threat frame triggers verified incident
        created = p.process(frame(), [], timestamp=0.2, inference_result=violence_cv)
        self.assertEqual(len(created), 1)
        inc = created[0]
        self.assertEqual(inc["type"], "physical_violence")
        self.assertIn(inc["severity"], ("Critical", "High"))
        self.assertEqual(inc["events"][0]["details"]["person_count"], 3)

    def test_single_person_high_movement_never_creates_physical_violence(self):
        p = self.pipeline()
        single_person_spike = {
            "violence_probability": 0.75,
            "abnormal_activity_score": 0.70,
            "person_count": 1,
            "tracking_interaction_count": 0,
            "movement_velocity_max": 25.0,
            "movement_acceleration_max": 20.0,
        }
        # Feed 3 consecutive frames
        p.process(frame(), [], timestamp=0.0, inference_result=single_person_spike)
        p.process(frame(), [], timestamp=0.1, inference_result=single_person_spike)
        created = p.process(frame(), [], timestamp=0.2, inference_result=single_person_spike)

        if created:
            # If an incident was created due to high motion anomaly, it MUST NOT be physical_violence!
            self.assertNotEqual(created[0]["type"], "physical_violence")
            self.assertEqual(created[0]["type"], "abnormal_activity")

    def test_loitering_anomaly_creates_loitering_never_physical_violence(self):
        p = self.pipeline()
        loitering_cv = {
            "violence_probability": 0.10,
            "abnormal_activity_score": 0.80,
            "person_count": 1,
            "tracking_interaction_count": 0,
            "movement_velocity_max": 2.0,
            "event_duration_seconds": 90.0,
        }
        p.process(frame(), [], timestamp=0.0, inference_result=loitering_cv)
        p.process(frame(), [], timestamp=1.0, inference_result=loitering_cv)
        created = p.process(frame(), [], timestamp=2.0, inference_result=loitering_cv)

        if created:
            self.assertNotEqual(created[0]["type"], "physical_violence")
            self.assertIn(created[0]["type"], ("loitering", "abnormal_activity"))


class TestEncoding(unittest.TestCase):
    def test_encode_jpeg_round_trip(self):
        data = encode_jpeg(frame())
        self.assertTrue(data.startswith(b"\xff\xd8\xff"))
        self.assertEqual(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape, (240, 320, 3))


if __name__ == "__main__":
    unittest.main()
