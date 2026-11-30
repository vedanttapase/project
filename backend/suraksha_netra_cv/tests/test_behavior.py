"""
Unit tests for Abnormal Activity and Behavioural Feature Extractor.
"""

import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from suraksha_netra_cv.behavior import BehaviorExtractor
from suraksha_netra_cv.models import PersonTrack


class TestBehaviorExtractor(unittest.TestCase):
    """Test kinematics, loitering, crowd dynamics, and anomaly scoring."""

    def setUp(self):
        self.extractor = BehaviorExtractor(
            fps=30.0,
            running_speed_threshold=10.0,
            abrupt_angle_threshold=60.0,
            loiter_time_threshold_sec=0.2,  # Short threshold for unit tests (~6 frames)
            loiter_radius_px=30.0,
        )

    def test_velocity_and_heading(self):
        # Move person linearly along +X axis (dx=6 px/frame)
        for i in range(5):
            x = 100.0 + i * 6.0
            det = PersonTrack(bbox=(x, 100.0, x + 40.0, 200.0), track_id=1)
            dets, metrics = self.extractor.process([det])

        mf = dets[0].movement
        self.assertIsNotNone(mf)
        self.assertAlmostEqual(mf.velocity, 6.0, delta=0.5)
        self.assertAlmostEqual(mf.heading, 0.0, delta=5.0)  # Heading east (0 deg)
        self.assertFalse(mf.is_running)

    def test_running_detection(self):
        # Move person at high velocity (dx=18 px/frame > threshold of 10.0)
        for i in range(4):
            x = 50.0 + i * 18.0
            det = PersonTrack(bbox=(x, 100.0, x + 40.0, 200.0), track_id=2)
            dets, metrics = self.extractor.process([det])

        mf = dets[0].movement
        self.assertTrue(mf.is_running)
        self.assertIn("person_running", metrics["abnormal_reasons"])
        self.assertGreater(metrics["abnormal_activity_score"], 0.15)

    def test_abrupt_trajectory_change(self):
        # Step 1: Move East (+X) for 3 frames
        for i in range(3):
            det = PersonTrack(bbox=(100.0 + i * 8.0, 100.0, 140.0 + i * 8.0, 200.0), track_id=3)
            self.extractor.process([det])

        # Step 2: Make sharp 90 degree turn South (+Y)
        det_turn = PersonTrack(bbox=(116.0, 108.0, 156.0, 208.0), track_id=3)
        dets, metrics = self.extractor.process([det_turn])

        mf = dets[0].movement
        self.assertGreater(mf.trajectory_change, 60.0)
        self.assertTrue(mf.is_abrupt_movement)
        self.assertIn("abrupt_trajectory_change", metrics["abnormal_reasons"])

    def test_loitering_detection(self):
        # Keep person in nearly same spot for 10 frames (> 6 frames loiter threshold)
        for i in range(10):
            # Minor jitter within 2 pixels
            det = PersonTrack(bbox=(150.0 + (i % 2), 150.0, 190.0, 250.0), track_id=4)
            dets, metrics = self.extractor.process([det])

        mf = dets[0].movement
        self.assertGreater(mf.loiter_duration_seconds, 0.0)
        self.assertIn("loitering_detected", metrics["abnormal_reasons"])

    def test_crowd_dispersion_and_aggregation(self):
        # Two people starting close together (dist = 50 px)
        det_a1 = PersonTrack(bbox=(100.0, 100.0, 140.0, 200.0), track_id=10)
        det_b1 = PersonTrack(bbox=(150.0, 100.0, 190.0, 200.0), track_id=11)
        _, m1 = self.extractor.process([det_a1, det_b1])
        self.assertAlmostEqual(m1["mean_inter_person_distance"], 50.0, delta=2.0)

        # Frame 2: Rapidly disperse away from each other (panic scattering)
        det_a2 = PersonTrack(bbox=(70.0, 100.0, 110.0, 200.0), track_id=10)
        det_b2 = PersonTrack(bbox=(210.0, 100.0, 250.0, 200.0), track_id=11)
        _, m2 = self.extractor.process([det_a2, det_b2])

        # Dispersion rate should be positive (distance increased)
        self.assertGreater(m2["crowd_dispersion_rate"], 30.0)


if __name__ == "__main__":
    unittest.main()
