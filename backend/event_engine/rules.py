"""Event rules evaluated over tracked person observations.

A track's reference point is the bottom-centre of its bounding box (its "foot point"),
which is the point that stands on the floor and is the right point for zone tests.

Each rule emits an event only on a state transition, so a person standing inside a zone
produces one entry event, not one per frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

Point = tuple[float, float]
Polygon = tuple[Point, ...]

MIN_POLYGON_POINTS = 3
MAX_POLYGON_POINTS = 200


class EventRuleError(ValueError):
    """A rule was configured with invalid parameters."""


@dataclass(frozen=True)
class TrackObservation:
    """One tracked person in one frame. bbox is (x1, y1, x2, y2) in pixels."""

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float

    @property
    def foot_point(self) -> Point:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


def validate_polygon(points: Sequence[Sequence[float]]) -> Polygon:
    """Return a validated polygon as a tuple of (x, y) floats, or raise EventRuleError."""
    if not isinstance(points, (list, tuple)):
        raise EventRuleError("polygon must be a list of [x, y] points")
    if not (MIN_POLYGON_POINTS <= len(points) <= MAX_POLYGON_POINTS):
        raise EventRuleError(f"polygon needs {MIN_POLYGON_POINTS}-{MAX_POLYGON_POINTS} points")
    cleaned: list[Point] = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise EventRuleError("each polygon point must be [x, y]")
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError) as exc:
            raise EventRuleError("polygon coordinates must be numbers") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise EventRuleError("polygon coordinates must be finite")
        cleaned.append((x, y))
    if _signed_area(cleaned) == 0.0:
        raise EventRuleError("polygon has zero area")
    return tuple(cleaned)


def _signed_area(points: Sequence[Point]) -> float:
    total = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Ray-casting test. Points exactly on an edge may fall either way; that is acceptable
    for a foot point and is documented rather than hidden."""
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _event(event_type: str, camera_id: str, timestamp: float, severity: str, **details) -> dict:
    return {
        "event_type": event_type,
        "camera_id": camera_id,
        "timestamp": timestamp,
        "severity": severity,
        "details": details,
    }


@dataclass
class RestrictedZoneRule:
    """Emit one event each time a tracked person enters the polygon."""

    name: str
    polygon: Polygon
    severity: str = "High"
    _inside: set[int] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self.polygon = validate_polygon(self.polygon)

    def evaluate(self, camera_id: str, timestamp: float, tracks: Iterable[TrackObservation]) -> list[dict]:
        events: list[dict] = []
        present: set[int] = set()
        for track in tracks:
            if point_in_polygon(track.foot_point, self.polygon):
                present.add(track.track_id)
                if track.track_id not in self._inside:
                    events.append(_event(
                        "restricted_zone_entry", camera_id, timestamp, self.severity,
                        zone=self.name, track_id=track.track_id, confidence=track.confidence,
                    ))
        self._inside = present
        return events


@dataclass
class LoiteringRule:
    """Emit one event per dwell episode once a track has stayed in the polygon for threshold_seconds."""

    name: str
    polygon: Polygon
    threshold_seconds: float
    severity: str = "Medium"
    _entered_at: dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _alerted: set[int] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self.polygon = validate_polygon(self.polygon)
        if not (isinstance(self.threshold_seconds, (int, float)) and math.isfinite(self.threshold_seconds)
                and self.threshold_seconds > 0):
            raise EventRuleError("threshold_seconds must be a positive number")

    def evaluate(self, camera_id: str, timestamp: float, tracks: Iterable[TrackObservation]) -> list[dict]:
        events: list[dict] = []
        present: set[int] = set()
        for track in tracks:
            if not point_in_polygon(track.foot_point, self.polygon):
                continue
            present.add(track.track_id)
            entered = self._entered_at.setdefault(track.track_id, timestamp)
            dwell = timestamp - entered
            if dwell >= self.threshold_seconds and track.track_id not in self._alerted:
                self._alerted.add(track.track_id)
                events.append(_event(
                    "loitering", camera_id, timestamp, self.severity,
                    zone=self.name, track_id=track.track_id,
                    dwell_seconds=round(dwell, 3), threshold_seconds=self.threshold_seconds,
                ))
        # A track that is no longer inside ends its dwell episode.
        for track_id in list(self._entered_at):
            if track_id not in present:
                del self._entered_at[track_id]
                self._alerted.discard(track_id)
        return events


@dataclass
class CrowdDensityRule:
    """Emit one event when the number of people in the polygon rises above max_people.

    The event carries the actual count. It is not re-emitted while the count stays above
    the limit, and it re-arms once the count drops back to the limit or below.
    """

    name: str
    polygon: Polygon
    max_people: int
    severity: str = "High"
    _over: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.polygon = validate_polygon(self.polygon)
        if isinstance(self.max_people, bool) or not isinstance(self.max_people, int) or self.max_people < 0:
            raise EventRuleError("max_people must be a non-negative integer")

    def evaluate(self, camera_id: str, timestamp: float, tracks: Iterable[TrackObservation]) -> list[dict]:
        count = sum(1 for t in tracks if point_in_polygon(t.foot_point, self.polygon))
        events: list[dict] = []
        if count > self.max_people and not self._over:
            self._over = True
            events.append(_event(
                "crowd_density", camera_id, timestamp, self.severity,
                zone=self.name, people_count=count, max_people=self.max_people,
            ))
        elif count <= self.max_people:
            self._over = False
        return events


RULE_TYPES = ("restricted_zone", "loitering", "crowd_density")
SEVERITIES = ("Low", "Medium", "High")


def build_rule(rule_type: str, name: str, config: dict, severity: str):
    """Validate a stored rule definition and return the engine object that evaluates it.

    This is the single place rule parameters are validated, shared by the API layer
    (before a rule is saved) and the camera pipeline (when rules are loaded).
    """
    if rule_type not in RULE_TYPES:
        raise EventRuleError(f"rule_type must be one of {', '.join(RULE_TYPES)}")
    if severity not in SEVERITIES:
        raise EventRuleError(f"severity must be one of {', '.join(SEVERITIES)}")
    if not isinstance(name, str) or not (1 <= len(name.strip()) <= 80):
        raise EventRuleError("name must be 1-80 characters")
    if not isinstance(config, dict):
        raise EventRuleError("config must be an object")
    polygon = config.get("polygon")
    if rule_type == "restricted_zone":
        return RestrictedZoneRule(name.strip(), validate_polygon(polygon), severity=severity)
    if rule_type == "loitering":
        return LoiteringRule(name.strip(), validate_polygon(polygon),
                             threshold_seconds=config.get("threshold_seconds"), severity=severity)
    return CrowdDensityRule(name.strip(), validate_polygon(polygon),
                            max_people=config.get("max_people"), severity=severity)
