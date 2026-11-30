"""
Unit tests for ByteTrack multi-person tracking algorithm.
"""

import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from suraksha_netra_cv.bytetrack import (
    ByteTracker,
    KalmanFilter,
    STrack,
    TrackState,
)
from suraksha_netra_cv.models import PersonTrack


class TestByteTrack(unittest.TestCase):
    """Test Kalman filtering and ByteTrack association."""

    def setUp(self):
        self.tracker = ByteTracker(
            track_thresh=0.5,
            match_thresh=0.8,
            low_thresh=0.1,
            track_buffer=5,  # Short buffer for testing track removal
        )
        self.tracker.reset()

    def test_kalman_filter_steps(self):
        kf = KalmanFilter()
        measurement = np.array([100.0, 100.0, 0.5, 200.0], dtype=np.float32)
        mean, cov = kf.initiate(measurement)
        self.assertEqual(mean.shape, (8,))
        self.assertEqual(cov.shape, (8, 8))

        pred_mean, pred_cov = kf.predict(mean, cov)
        self.assertEqual(pred_mean.shape, (8,))

        next_measurement = np.array([105.0, 102.0, 0.5, 200.0], dtype=np.float32)
        up_mean, up_cov = kf.update(pred_mean, pred_cov, next_measurement)
        self.assertEqual(up_mean.shape, (8,))
        self.assertAlmostEqual(up_mean[0], 105.0, delta=5.0)

    def test_single_track_persistence(self):
        # Frame 1: Person at (100, 100, 150, 250)
        det1 = PersonTrack(bbox=(100.0, 100.0, 150.0, 250.0), confidence=0.90)
        res1 = self.tracker.update([det1])
        self.assertEqual(len(res1), 1)
        first_id = res1[0].track_id
        self.assertIsNotNone(first_id)

        # Frame 2: Person moves slightly to (105, 102, 155, 252)
        det2 = PersonTrack(bbox=(105.0, 102.0, 155.0, 252.0), confidence=0.88)
        res2 = self.tracker.update([det2])
        self.assertEqual(len(res2), 1)
        self.assertEqual(res2[0].track_id, first_id)

        # Frame 3: Person moves to (110, 104, 160, 254)
        det3 = PersonTrack(bbox=(110.0, 104.0, 160.0, 254.0), confidence=0.85)
        res3 = self.tracker.update([det3])
        self.assertEqual(len(res3), 1)
        self.assertEqual(res3[0].track_id, first_id)

    def test_multi_person_tracking(self):
        # Two distinct people
        det_a1 = PersonTrack(bbox=(50.0, 50.0, 100.0, 200.0), confidence=0.92)
        det_b1 = PersonTrack(bbox=(300.0, 100.0, 360.0, 280.0), confidence=0.89)

        res1 = self.tracker.update([det_a1, det_b1])
        self.assertEqual(len(res1), 2)
        id_a = res1[0].track_id
        id_b = res1[1].track_id
        self.assertNotEqual(id_a, id_b)

        # Frame 2: Both move slightly
        det_a2 = PersonTrack(bbox=(52.0, 51.0, 102.0, 201.0), confidence=0.91)
        det_b2 = PersonTrack(bbox=(304.0, 102.0, 364.0, 282.0), confidence=0.87)

        res2 = self.tracker.update([det_a2, det_b2])
        self.assertEqual(res2[0].track_id, id_a)
        self.assertEqual(res2[1].track_id, id_b)

    def test_two_stage_low_confidence_matching(self):
        """
        Core ByteTrack capability:
        In frame 1, person is detected with high score (0.90) and track is initiated.
        In frame 2, due to occlusion/blur, confidence drops to 0.35 (below 0.5 track_thresh).
        ByteTrack must recover and associate this low-confidence detection to the active track.
        """
        det1 = PersonTrack(bbox=(200.0, 150.0, 280.0, 350.0), confidence=0.90)
        res1 = self.tracker.update([det1])
        assigned_id = res1[0].track_id

        # Low confidence detection at nearly identical location
        det2 = PersonTrack(bbox=(204.0, 152.0, 284.0, 352.0), confidence=0.35)
        res2 = self.tracker.update([det2])

        self.assertEqual(len(res2), 1)
        self.assertEqual(res2[0].track_id, assigned_id)

    def test_track_expiration_and_removal(self):
        # Add a person
        det = PersonTrack(bbox=(100.0, 100.0, 150.0, 250.0), confidence=0.90)
        self.tracker.update([det])
        self.assertEqual(len(self.tracker.tracked_stracks), 1)

        # Run empty frames beyond track_buffer (buffer=5)
        for _ in range(8):
            self.tracker.update([])

        # Track should be removed from active and lost lists
        self.assertEqual(len(self.tracker.tracked_stracks), 0)
        self.assertEqual(len(self.tracker.lost_stracks), 0)

    def test_tracker_reset(self):
        det = PersonTrack(bbox=(100.0, 100.0, 150.0, 250.0), confidence=0.90)
        res = self.tracker.update([det])
        self.assertGreater(res[0].track_id, 0)

        self.tracker.reset()
        self.assertEqual(len(self.tracker.tracked_stracks), 0)
        self.assertEqual(self.tracker.frame_id, 0)


if __name__ == "__main__":
    unittest.main()
