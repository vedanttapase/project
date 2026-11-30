"""Event rule tests. Pure Python; time is supplied explicitly so dwell logic is deterministic."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from event_engine import (  # noqa: E402
    CrowdDensityRule,
    EventRuleError,
    LoiteringRule,
    RestrictedZoneRule,
    TrackObservation,
    point_in_polygon,
    validate_polygon,
)

SQUARE = [[0, 0], [100, 0], [100, 100], [0, 100]]


def person(track_id, x, y, w=20, h=40, conf=0.9):
    """Person whose foot point (bottom-centre) is exactly (x, y)."""
    return TrackObservation(track_id, (x - w / 2, y - h, x + w / 2, y), conf)


class TestPointInPolygon(unittest.TestCase):
    def test_inside_and_outside(self):
        poly = validate_polygon(SQUARE)
        self.assertTrue(point_in_polygon((50, 50), poly))
        self.assertFalse(point_in_polygon((150, 50), poly))
        self.assertFalse(point_in_polygon((-1, 50), poly))

    def test_concave_polygon(self):
        # L-shape: the notch at (75, 75) is outside.
        poly = validate_polygon([[0, 0], [100, 0], [100, 50], [50, 50], [50, 100], [0, 100]])
        self.assertTrue(point_in_polygon((25, 75), poly))
        self.assertFalse(point_in_polygon((75, 75), poly))


class TestPolygonValidation(unittest.TestCase):
    def test_rejects_too_few_points(self):
        with self.assertRaises(EventRuleError):
            validate_polygon([[0, 0], [1, 1]])

    def test_rejects_non_finite_and_non_numeric(self):
        with self.assertRaises(EventRuleError):
            validate_polygon([[0, 0], [float("nan"), 1], [1, 1]])
        with self.assertRaises(EventRuleError):
            validate_polygon([[0, 0], ["a", 1], [1, 1]])

    def test_rejects_zero_area(self):
        with self.assertRaises(EventRuleError):
            validate_polygon([[0, 0], [5, 5], [10, 10]])

    def test_rejects_bad_point_shape(self):
        with self.assertRaises(EventRuleError):
            validate_polygon([[0, 0, 0], [1, 0], [1, 1]])


class TestRestrictedZone(unittest.TestCase):
    def test_entry_emits_once_per_entry(self):
        rule = RestrictedZoneRule("Gate", SQUARE)
        self.assertEqual(rule.evaluate("cam1", 0.0, [person(1, 150, 50)]), [])
        ev = rule.evaluate("cam1", 1.0, [person(1, 50, 50)])
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["event_type"], "restricted_zone_entry")
        self.assertEqual(ev[0]["details"]["track_id"], 1)
        # Still inside on later frames: no repeat.
        self.assertEqual(rule.evaluate("cam1", 2.0, [person(1, 60, 60)]), [])

    def test_leave_and_reenter_emits_again(self):
        rule = RestrictedZoneRule("Gate", SQUARE)
        rule.evaluate("cam1", 0.0, [person(1, 50, 50)])
        rule.evaluate("cam1", 1.0, [person(1, 150, 50)])
        ev = rule.evaluate("cam1", 2.0, [person(1, 50, 50)])
        self.assertEqual(len(ev), 1)

    def test_foot_point_is_used_not_box_centre(self):
        rule = RestrictedZoneRule("Gate", SQUARE)
        # Box spans y 80..130, centre at y=105 (outside), foot at y=130 (outside): no event.
        outside = TrackObservation(7, (40, 80, 60, 130), 0.9)
        self.assertEqual(rule.evaluate("cam1", 0.0, [outside]), [])
        # Box spans y -10..40 (centre outside, foot at 40 inside): event.
        inside_by_foot = TrackObservation(8, (40, -10, 60, 40), 0.9)
        self.assertEqual(len(rule.evaluate("cam1", 1.0, [inside_by_foot])), 1)

    def test_multiple_tracks_each_emit(self):
        rule = RestrictedZoneRule("Gate", SQUARE)
        ev = rule.evaluate("cam1", 0.0, [person(1, 10, 10), person(2, 90, 90), person(3, 500, 500)])
        self.assertEqual(sorted(e["details"]["track_id"] for e in ev), [1, 2])


class TestLoitering(unittest.TestCase):
    def test_emits_only_after_threshold(self):
        rule = LoiteringRule("Bench", SQUARE, threshold_seconds=10)
        self.assertEqual(rule.evaluate("cam1", 0.0, [person(1, 50, 50)]), [])
        self.assertEqual(rule.evaluate("cam1", 9.9, [person(1, 50, 50)]), [])
        ev = rule.evaluate("cam1", 10.0, [person(1, 50, 50)])
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["event_type"], "loitering")
        self.assertGreaterEqual(ev[0]["details"]["dwell_seconds"], 10.0)

    def test_single_event_per_dwell_episode(self):
        rule = LoiteringRule("Bench", SQUARE, threshold_seconds=5)
        rule.evaluate("cam1", 0.0, [person(1, 50, 50)])
        self.assertEqual(len(rule.evaluate("cam1", 6.0, [person(1, 50, 50)])), 1)
        self.assertEqual(rule.evaluate("cam1", 30.0, [person(1, 50, 50)]), [])

    def test_leaving_resets_dwell(self):
        rule = LoiteringRule("Bench", SQUARE, threshold_seconds=5)
        rule.evaluate("cam1", 0.0, [person(1, 50, 50)])
        rule.evaluate("cam1", 3.0, [person(1, 150, 50)])          # leaves
        rule.evaluate("cam1", 4.0, [person(1, 50, 50)])           # returns, dwell restarts
        self.assertEqual(rule.evaluate("cam1", 8.0, [person(1, 50, 50)]), [])  # only 4 s
        self.assertEqual(len(rule.evaluate("cam1", 9.0, [person(1, 50, 50)])), 1)

    def test_disappearing_track_resets(self):
        rule = LoiteringRule("Bench", SQUARE, threshold_seconds=5)
        rule.evaluate("cam1", 0.0, [person(1, 50, 50)])
        rule.evaluate("cam1", 2.0, [])                            # track gone
        self.assertEqual(rule.evaluate("cam1", 4.0, [person(1, 50, 50)]), [])

    def test_rejects_non_positive_threshold(self):
        for bad in [0, -1, float("inf"), "10"]:
            with self.subTest(threshold=bad):
                with self.assertRaises(EventRuleError):
                    LoiteringRule("Bench", SQUARE, threshold_seconds=bad)


class TestCrowdDensity(unittest.TestCase):
    def test_emits_actual_count_when_exceeded(self):
        rule = CrowdDensityRule("Platform", SQUARE, max_people=2)
        self.assertEqual(rule.evaluate("cam1", 0.0, [person(1, 10, 10), person(2, 20, 20)]), [])
        ev = rule.evaluate("cam1", 1.0, [person(1, 10, 10), person(2, 20, 20), person(3, 30, 30)])
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["event_type"], "crowd_density")
        self.assertEqual(ev[0]["details"]["people_count"], 3)
        self.assertEqual(ev[0]["details"]["max_people"], 2)

    def test_no_repeat_while_still_over(self):
        rule = CrowdDensityRule("Platform", SQUARE, max_people=1)
        crowd = [person(1, 10, 10), person(2, 20, 20)]
        self.assertEqual(len(rule.evaluate("cam1", 0.0, crowd)), 1)
        self.assertEqual(rule.evaluate("cam1", 1.0, crowd), [])

    def test_rearms_after_dropping_to_limit(self):
        rule = CrowdDensityRule("Platform", SQUARE, max_people=1)
        crowd = [person(1, 10, 10), person(2, 20, 20)]
        self.assertEqual(len(rule.evaluate("cam1", 0.0, crowd)), 1)
        rule.evaluate("cam1", 1.0, [person(1, 10, 10)])          # back to limit: re-arm
        self.assertEqual(len(rule.evaluate("cam1", 2.0, crowd)), 1)

    def test_only_counts_people_inside_polygon(self):
        rule = CrowdDensityRule("Platform", SQUARE, max_people=1)
        ev = rule.evaluate("cam1", 0.0, [person(1, 10, 10), person(2, 500, 500), person(3, 600, 600)])
        self.assertEqual(ev, [])

    def test_rejects_invalid_max(self):
        for bad in [-1, 1.5, True, "3"]:
            with self.subTest(max_people=bad):
                with self.assertRaises(EventRuleError):
                    CrowdDensityRule("Platform", SQUARE, max_people=bad)


if __name__ == "__main__":
    unittest.main()
