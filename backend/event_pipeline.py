"""Connects tracked person observations to the event engine and the store.

One CameraEventPipeline per camera. The camera worker calls process() once per processed
frame with the frame it actually read and the tracks YOLO+tracker produced for that frame.
Nothing is synthesized here: an event exists only if a configured rule fired on a real track.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import logging
from typing import Callable, Sequence

import numpy as np

import cv2
from event_engine import TrackObservation, build_rule
from product_store import Store
from risk_engine import RiskEngine, RiskFeatures

logger = logging.getLogger(__name__)

IncidentCallback = Callable[[dict], None]


class PipelineError(RuntimeError):
    pass


def check_frame(frame) -> None:
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise PipelineError("frame must be a BGR uint8 array of shape (H, W, 3)")


def encode_jpeg(frame: np.ndarray, quality: int = 90) -> bytes:
    check_frame(frame)
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise PipelineError("JPEG encoding of the frame failed")
    return buffer.tobytes()


class CameraEventPipeline:
    def __init__(self, store: Store, camera_id: str, on_incident: IncidentCallback | None = None,
                 risk_engine: RiskEngine | None = None) -> None:
        self.store = store
        self.camera_id = camera_id
        self.on_incident = on_incident
        self.risk_engine = risk_engine or RiskEngine(allow_untrained_fallback=True)
        self._rules: list[tuple[int, object]] = []
        self._threat_history: deque[bool] = deque(maxlen=5)
        self.reload()

    def reload(self) -> None:
        """Rebuild rule state from the database. Call after rules change. Resets dwell and count state."""
        loaded = []
        for row in self.store.enabled_rules_for_camera(self.camera_id):
            rule = build_rule(row["rule_type"], row["name"], row["config"], row["severity"])
            loaded.append((row["id"], rule))
        self._rules = loaded
        if hasattr(self, "_threat_history"):
            self._threat_history.clear()

    @property
    def rule_count(self) -> int:
        return len(self._rules)

    def process(self, frame: np.ndarray, tracks: Sequence[TrackObservation], *,
                timestamp: float, observed_at: str | None = None,
                inference_result: Any = None) -> list[dict]:
        """Evaluate rules and risk engine on this frame. Returns the incidents created (may be empty)."""
        check_frame(frame)  # validated on every call, even when no rule would use it
        if not self._rules and inference_result is None:
            return []
        when = observed_at or datetime.now(timezone.utc).isoformat()
        track_list = list(tracks)
        triggered: list[tuple[int | None, dict]] = []
        for rule_id, rule in self._rules:
            for event in rule.evaluate(self.camera_id, timestamp, track_list):
                triggered.append((rule_id, event))

        if inference_result is not None:
            try:
                features = RiskFeatures.from_cv_result(inference_result)

                # Threat signal components:
                # 1. Violence threat signal:
                #    - Multi-person altercation (person_count >= 2 and spatial contact)
                #    - OR corroborated single-target/merged-box violent assault (Requirement 4)
                has_multi_violence = (
                    features.violence_probability >= 0.50
                    and features.person_count >= 2
                    and (features.tracking_interaction_count >= 1 or features.person_count >= 3)
                )
                has_corroborated_violence = (
                    features.violence_probability >= 0.70
                    and features.movement_velocity_max >= 15.0
                    and features.movement_acceleration_max >= 10.0
                    and features.abnormal_activity_score >= 0.60
                    and (features.pose_distortion_score >= 0.50 or features.event_duration_seconds >= 2.0)
                )
                has_violence_threat = bool(has_multi_violence or has_corroborated_violence)

                has_fall_threat = (
                    features.fall_detected == 1
                    or features.pose_distortion_score >= 0.65
                )
                has_crowd_threat = (
                    features.person_count >= 3
                    and features.tracking_interaction_count >= 3
                )
                has_motion_anomaly = (
                    features.abnormal_activity_score >= 0.55
                    or (features.movement_velocity_max >= 20.0 and features.movement_acceleration_max >= 15.0)
                )

                # Female Safety threat detection integration
                fs_cat = getattr(features, "female_safety_category", "NORMAL_ACTIVITY")
                fs_lvl = getattr(features, "female_safety_alert_level", "LOW")
                has_female_safety_threat = fs_lvl in ("HIGH", "CRITICAL") or fs_cat in (
                    "COERCIVE_BEHAVIOUR", "PURSUIT", "GROUP_INTIMIDATION", "BLOCKED_ESCAPE",
                    "FORCED_RESTRAINT", "FORCED_DRAGGING", "PHYSICAL_ASSAULT", "POSSIBLE_SEXUAL_VIOLENCE"
                )

                has_threat_signal = bool(
                    has_violence_threat
                    or has_fall_threat
                    or has_crowd_threat
                    or has_motion_anomaly
                    or has_female_safety_threat
                )

                self._threat_history.append(has_threat_signal)

                # Temporal persistence requirement:
                # Require at least 3 consecutive frames with threat signal (or >= 3 out of last 5 frames)
                # before creating an incident, suppressing isolated frame spikes.
                history = list(self._threat_history)
                persisted = (
                    len(history) >= 3
                    and (sum(history) >= 3 or all(history[-3:]))
                )

                if has_threat_signal and persisted:
                    risk = self.risk_engine.classify(features)
                    if risk.get("risk_level") in ("HIGH", "CRITICAL"):
                        event_title = risk.get("event", "")
                        event_title_lower = event_title.lower()

                        # Event type routing adhering to Product Store valid_event_types:
                        # ("restricted_zone_entry", "loitering", "crowd_density", "physical_violence",
                        #  "fall_detected", "abnormal_activity", "intrusion", "fire", "weapon", "vandalism", "abandoned_object")
                        if fs_cat in ("FORCED_RESTRAINT", "FORCED_DRAGGING", "PHYSICAL_ASSAULT", "POSSIBLE_SEXUAL_VIOLENCE"):
                            evt_type = "physical_violence"
                        elif fs_cat in ("COERCIVE_BEHAVIOUR", "PURSUIT", "GROUP_INTIMIDATION", "BLOCKED_ESCAPE"):
                            evt_type = "abnormal_activity"
                        elif (features.person_count >= 2 or has_corroborated_violence) and "violence" in event_title_lower:
                            evt_type = "physical_violence"
                        elif "fall" in event_title_lower or features.fall_detected == 1:
                            evt_type = "fall_detected"
                        elif "loitering" in event_title_lower:
                            evt_type = "loitering"
                        elif features.person_count <= 1:
                            # Single person anomaly without corroborated violent dynamics is abnormal_activity, NEVER physical_violence
                            evt_type = "abnormal_activity"
                        else:
                            evt_type = "abnormal_activity"

                        severity = "Critical" if risk["risk_level"] == "CRITICAL" else "High"
                        triggered.append((None, {
                            "camera_id": self.camera_id,
                            "event_type": evt_type,
                            "severity": severity,
                            "details": {
                                "risk_level": risk["risk_level"],
                                "confidence": risk["confidence"],
                                "action": risk["action"],
                                "human_verification": risk["human_verification"],
                                "person_count": risk["person_count"],
                                "event_title": risk["event"],
                                "female_safety_category": fs_cat,
                                "female_safety_alert_level": fs_lvl,
                                "female_safety_factors": getattr(features, "female_safety_factors", []),
                                "contributing_models": risk.get("contributing_models", []),
                            }
                        }))
                        # Clear history after incident creation to prevent repeat alarms on every immediate frame
                        self._threat_history.clear()
            except Exception as exc:
                logger.warning("Inference risk evaluation failed: %s", exc)

        if not triggered:
            return []
        jpeg = encode_jpeg(frame)  # one snapshot of the real frame shared by this frame's events
        created = []
        for rule_id, event in triggered:
            incident = self.store.record_triggered_event(
                rule_id=rule_id, event=event, jpeg=jpeg, observed_at=when)
            created.append(incident)
            if self.on_incident is not None:
                self.on_incident(incident)
        return created
