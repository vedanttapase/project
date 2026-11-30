"""
Unit tests for Human Pose Estimation, Biomechanics, and Fall Indicator.
"""

import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from suraksha_netra_cv.pose import (
    compute_body_tilt_angle,
    compute_aspect_ratio,
    classify_posture,
    calculate_fall_indicator,
    estimate_pose_from_bbox,
    PoseEstimator,
)
from suraksha_netra_cv.models import PoseKeypoints, PersonTrack


def create_synthetic_keypoints(posture: str = "standing") -> list:
    """Helper to generate 17 COCO keypoints for specific poses."""
    # 0: nose, 1: leye, 2: reye, 3: lear, 4: rear
    # 5: lsho, 6: rsho, 7: lelb, 8: relb, 9: lwri, 10: rwri
    # 11: lhip, 12: rhip, 13: lkne, 14: rkne, 15: lank, 16: rank
    kps = [(0.0, 0.0, 0.9)] * 17

    if posture == "standing":
        # Upright: head at y=50, shoulders at y=100, hips at y=250, knees at y=400, ankles at y=550
        kps[0] = (200.0, 50.0, 0.9)     # nose
        kps[5] = (175.0, 100.0, 0.9)    # left shoulder
        kps[6] = (225.0, 100.0, 0.9)    # right shoulder
        kps[11] = (180.0, 250.0, 0.9)   # left hip
        kps[12] = (220.0, 250.0, 0.9)   # right hip
        kps[13] = (180.0, 400.0, 0.9)   # left knee
        kps[14] = (220.0, 400.0, 0.9)   # right knee
        kps[15] = (180.0, 550.0, 0.9)   # left ankle
        kps[16] = (220.0, 550.0, 0.9)   # right ankle

    elif posture == "fallen_horizontal":
        # Horizontal on floor: head at x=100, y=500; shoulders at x=180, y=500; hips at x=320, y=500
        kps[0] = (100.0, 500.0, 0.9)    # nose
        kps[5] = (180.0, 480.0, 0.9)    # left shoulder
        kps[6] = (180.0, 520.0, 0.9)    # right shoulder
        kps[11] = (320.0, 485.0, 0.9)   # left hip
        kps[12] = (320.0, 515.0, 0.9)   # right hip
        kps[13] = (420.0, 490.0, 0.9)   # left knee
        kps[14] = (420.0, 510.0, 0.9)   # right knee
        kps[15] = (520.0, 490.0, 0.9)   # left ankle
        kps[16] = (520.0, 510.0, 0.9)   # right ankle

    elif posture == "sitting":
        # Sitting: shoulders at y=150, hips at y=280, knees at y=290 (horizontal thighs), ankles at y=420
        kps[0] = (200.0, 100.0, 0.9)
        kps[5] = (175.0, 150.0, 0.9)
        kps[6] = (225.0, 150.0, 0.9)
        kps[11] = (180.0, 280.0, 0.9)
        kps[12] = (220.0, 280.0, 0.9)
        kps[13] = (260.0, 290.0, 0.9)   # knees out front
        kps[14] = (260.0, 290.0, 0.9)
        kps[15] = (260.0, 420.0, 0.9)
        kps[16] = (260.0, 420.0, 0.9)

    return kps


class TestPoseEstimation(unittest.TestCase):
    """Test pose biomechanical calculations and posture assessment."""

    def test_tilt_angle_standing_vs_fallen(self):
        standing_kps = create_synthetic_keypoints("standing")
        tilt_standing = compute_body_tilt_angle(standing_kps)
        self.assertLess(tilt_standing, 15.0, "Standing person should have near 0 deg tilt")

        fallen_kps = create_synthetic_keypoints("fallen_horizontal")
        tilt_fallen = compute_body_tilt_angle(fallen_kps)
        self.assertGreater(tilt_fallen, 70.0, "Prone person should have tilt close to 90 deg")

    def test_aspect_ratio(self):
        tall_box = (100.0, 100.0, 160.0, 400.0)  # w=60, h=300 -> 0.20
        wide_box = (100.0, 400.0, 500.0, 550.0)  # w=400, h=150 -> 2.66
        self.assertLess(compute_aspect_ratio(tall_box), 0.5)
        self.assertGreater(compute_aspect_ratio(wide_box), 2.0)

    def test_posture_classification(self):
        standing_kps = create_synthetic_keypoints("standing")
        bbox_standing = (150.0, 40.0, 250.0, 560.0)
        tilt_standing = compute_body_tilt_angle(standing_kps, bbox_standing)
        posture_stand = classify_posture(standing_kps, bbox_standing, tilt_standing)
        self.assertEqual(posture_stand, "standing")

        fallen_kps = create_synthetic_keypoints("fallen_horizontal")
        bbox_fallen = (80.0, 460.0, 540.0, 540.0)
        tilt_fallen = compute_body_tilt_angle(fallen_kps, bbox_fallen)
        posture_fall = classify_posture(fallen_kps, bbox_fallen, tilt_fallen)
        self.assertIn(posture_fall, ["prone", "fallen"])

    def test_fall_indicator_metric(self):
        # 1. Normal upright person: should have low fall score and is_fall=False
        standing_kps = create_synthetic_keypoints("standing")
        bbox_standing = (150.0, 40.0, 250.0, 560.0)
        tilt_standing = compute_body_tilt_angle(standing_kps, bbox_standing)
        score_stand, is_fall_stand = calculate_fall_indicator(standing_kps, bbox_standing, tilt_standing)

        self.assertLess(score_stand, 0.35)
        self.assertFalse(is_fall_stand)

        # 2. Fallen horizontal person on ground: should have high fall score and is_fall=True
        fallen_kps = create_synthetic_keypoints("fallen_horizontal")
        bbox_fallen = (80.0, 460.0, 540.0, 540.0)
        tilt_fallen = compute_body_tilt_angle(fallen_kps, bbox_fallen)
        score_fall, is_fall_true = calculate_fall_indicator(fallen_kps, bbox_fallen, tilt_fallen)

        self.assertGreater(score_fall, 0.65)
        self.assertTrue(is_fall_true)

    def test_estimate_pose_from_bbox(self):
        bbox = (100.0, 50.0, 180.0, 350.0)
        pk = estimate_pose_from_bbox(bbox)
        self.assertEqual(len(pk.keypoints), 17)
        self.assertFalse(pk.is_fall)
        self.assertEqual(pk.posture, "standing")

        # Wide bounding box (collapsed on floor)
        wide_bbox = (50.0, 300.0, 400.0, 390.0)
        pk_wide = estimate_pose_from_bbox(wide_bbox)
        self.assertTrue(pk_wide.is_fall)
        self.assertIn(pk_wide.posture, ["prone", "fallen"])

    def test_pose_estimator_fallback_mode(self):
        estimator = PoseEstimator(
            model_name="nonexistent_model_xyz",
            device="cpu",
            fallback_on_missing=True,
        )
        status = estimator.get_status()
        self.assertEqual(status["status"], "unavailable")
        self.assertEqual(status["fallback"], "bbox_heuristic_posture")

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = [PersonTrack(bbox=(100.0, 50.0, 180.0, 350.0))]
        results = estimator.estimate(dummy_frame, dets)
        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].keypoints), 17)
        self.assertEqual(results[0].method, "bbox_heuristic")

    def test_pose_estimator_strict_mode_raises(self):
        with self.assertRaises(RuntimeError):
            PoseEstimator(
                model_name="nonexistent_model_xyz",
                device="cpu",
                fallback_on_missing=False,
            )

    def test_pose_estimator_loaded_or_fallback_status(self):
        estimator = PoseEstimator(
            model_name="yolov8n-pose",
            device="cpu",
            fallback_on_missing=True,
        )
        status = estimator.get_status()
        self.assertIn("status", status)
        self.assertIn(status["status"], ["loaded", "unavailable"])
        if status["status"] == "loaded":
            self.assertEqual(status["inference_mode"], "yolo_pose")
        else:
            self.assertEqual(status["fallback"], "bbox_heuristic_posture")


if __name__ == "__main__":
    unittest.main()
