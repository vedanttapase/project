"""Configurable, rule-based event engine.

Pure Python. No camera, model or network dependency, so every rule is unit-tested.
Time is supplied by the caller (observation timestamps in seconds), never read from
the wall clock, which keeps dwell-time logic deterministic.
"""

from .rules import (
    RULE_TYPES,
    SEVERITIES,
    CrowdDensityRule,
    EventRuleError,
    LoiteringRule,
    RestrictedZoneRule,
    TrackObservation,
    build_rule,
    point_in_polygon,
    validate_polygon,
)

__all__ = [
    "RULE_TYPES",
    "SEVERITIES",
    "build_rule",
    "CrowdDensityRule",
    "EventRuleError",
    "LoiteringRule",
    "RestrictedZoneRule",
    "TrackObservation",
    "point_in_polygon",
    "validate_polygon",
]
