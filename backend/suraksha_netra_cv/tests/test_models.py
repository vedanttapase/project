"""
Unit tests for unified data models, contracts, and OpenCV annotation helpers.
"""

import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from suraksha_netra_cv.models import (
    Keypoint,
    PoseKeypoints,
    MovementFeatures,
    PersonTrack,
    FrameInferenceResult,
    annotate_frame,
    COCO_KEYPOINTS,
    SKELETON_PAIRS,
)
from suraksha_netra_cv.detector import Detection, DetectionResult


class TestModelsContracts(unittest.TestCase):
    """Test data contracts and serialization."""

    def test_coco_definitions(self):
        self.assertEqual(len(COCO_KEYPOINTS), 17)
        self.assertEqual(COCO_KEYPOINTS[0], "nose")
        self.assertEqual(COCO_KEYPOINTS[16], "right_ankle")
        self.assertGreaterEqual(len(SKELETON_PAIRS), 10)

    def test_keypoint(self):
        kp = Keypoint(x=100.5, y=200.5, confidence=0.92, name="nose")
        d = kp.to_dict()
        self.assertEqual(d["x"], 100.5)
        self.assertEqual(d["name"], "nose")
        kp2 = Keypoint.from_dict(d)
        self.assertEqual(kp2.x, 100.5)
        self.assertEqual(kp2.confidence, 0.92)

    def test_pose_keypoints(self):
        kps = [(float(i * 10), float(i * 20), 0.85) for i in range(17)]
        pk = PoseKeypoints(
            keypoints=kps,
            tilt_angle=12.5,
            aspect_ratio=0.45,
            posture="standing",
            fall_indicator=0.15,
            is_fall=False,
        )
        d = pk.to_dict()
        self.assertEqual(d["posture"], "standing")
        self.assertEqual(d["tilt_angle"], 12.5)
        self.assertFalse(d["is_fall"])

        pk_reconstructed = PoseKeypoints.from_dict(d)
        self.assertEqual(len(pk_reconstructed.keypoints), 17)
        self.assertEqual(pk_reconstructed.posture, "standing")
        self.assertEqual(pk_reconstructed.aspect_ratio, 0.45)

    def test_movement_features(self):
        mf = MovementFeatures(
            velocity=15.2,
            vx=12.0,
            vy=9.3,
            acceleration=2.1,
            heading=38.5,
            trajectory_change=5.2,
            loiter_duration_seconds=0.0,
            is_running=True,
            is_abrupt_movement=False,
        )
        d = mf.to_dict()
        self.assertEqual(d["velocity"], 15.2)
        self.assertTrue(d["is_running"])

        mf2 = MovementFeatures.from_dict(d)
        self.assertEqual(mf2.heading, 38.5)
        self.assertTrue(mf2.is_running)

    def test_person_track_and_normalized_bbox(self):
        track = PersonTrack(
            class_name="person",
            confidence=0.95,
            bbox=(100.0, 150.0, 300.0, 550.0),
            track_id=42,
        )
        self.assertEqual(track.width, 200.0)
        self.assertEqual(track.height, 400.0)
        self.assertEqual(track.centroid, (200.0, 350.0))

        # Compute normalized bbox on 1000x1000 frame
        nb = track.compute_normalized_bbox(1000, 1000)
        self.assertAlmostEqual(nb[0], 0.10)
        self.assertAlmostEqual(nb[1], 0.15)
        self.assertAlmostEqual(nb[2], 0.30)
        self.assertAlmostEqual(nb[3], 0.55)

        d = track.to_dict()
        self.assertIn("bbox_normalized", d)
        self.assertEqual(d["track_id"], 42)

        track_rec = PersonTrack.from_dict(d)
        self.assertEqual(track_rec.track_id, 42)
        self.assertEqual(track_rec.bbox, (100.0, 150.0, 300.0, 550.0))

    def test_frame_inference_result_serialization(self):
        pt = PersonTrack(
            bbox=(50.0, 60.0, 120.0, 240.0),
            confidence=0.88,
            track_id=1,
            movement=MovementFeatures(velocity=4.5),
        )
        result = FrameInferenceResult(
            camera_id="cam_entry",
            timestamp="2026-11-13T12:00:00Z",
            detections=[pt],
            person_count=1,
            processing_time_ms=22.5,
            frame_shape=(480, 640),
            violence_probability=0.05,
            action_label="normal_walking",
            abnormal_activity_score=0.10,
        )

        d = result.to_dict()
        self.assertEqual(d["camera_id"], "cam_entry")
        self.assertEqual(d["person_count"], 1)
        self.assertEqual(len(d["detections"]), 1)

        result_rec = FrameInferenceResult.from_dict(d)
        self.assertEqual(result_rec.camera_id, "cam_entry")
        self.assertEqual(result_rec.person_count, 1)
        self.assertEqual(result_rec.detections[0].track_id, 1)

    def test_annotate_frame(self):
        # Create dummy frame (black image 480x640x3)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create synthetic 17-keypoint pose
        kps = [(150.0, 100.0 + i * 15, 0.9) for i in range(17)]
        pose = PoseKeypoints(
            keypoints=kps,
            tilt_angle=80.0,
            posture="fallen",
            is_fall=True,
            fall_indicator=0.85,
        )
        track = PersonTrack(
            bbox=(100.0, 100.0, 250.0, 400.0),
            confidence=0.91,
            track_id=7,
            pose=pose,
            movement=MovementFeatures(velocity=14.0, vx=5.0, vy=-2.0, is_running=True),
        )

        res = FrameInferenceResult(
            camera_id="test_cam",
            timestamp="2026-11-13T12:00:00Z",
            detections=[track],
            person_count=1,
            processing_time_ms=18.0,
            fall_alert=True,
            violence_probability=0.72,
        )

        annotated = annotate_frame(frame, res)
        self.assertEqual(annotated.shape, frame.shape)
        self.assertEqual(annotated.dtype, np.uint8)
        # Should have modified pixels (not blank black anymore)
        self.assertGreater(np.sum(annotated), 0)


if __name__ == "__main__":
    unittest.main()
