"""XGBoost and Scikit-learn Risk Classification Engine for SURAKSHA NETRA.

Features:
- 9-dimensional kinematic, posture, and behavioural feature vector
- Multi-class output categories: LOW, MEDIUM, HIGH, CRITICAL
- Action recommendations: MONITOR, LOG, SEND_ALERT, ESCALATE
- Mandatory human verification enforcement before emergency escalation
- Seamless XGBoost execution with automatic GradientBoostingClassifier fallback
- Strict status tracking: `is_trained: bool` (never pretend untrained model is production-ready)
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger("suraksha.risk_engine")

# Graceful XGBoost / scikit-learn import
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    xgb = None
    HAS_XGBOOST = False

from sklearn.ensemble import GradientBoostingClassifier
import joblib


FEATURE_NAMES: List[str] = [
    "violence_probability",        # float (0.0 - 1.0)
    "abnormal_activity_score",     # float (0.0 - 1.0)
    "fall_detected",               # int (0 or 1)
    "pose_distortion_score",       # float (0.0 - 1.0)
    "movement_velocity_max",       # float
    "movement_acceleration_max",   # float
    "person_count",                # int
    "event_duration_seconds",      # float
    "tracking_interaction_count",  # int
]

RISK_LEVELS: List[str] = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

ACTION_MAP: Dict[str, str] = {
    "LOW": "MONITOR",
    "MEDIUM": "LOG",
    "HIGH": "SEND_ALERT",
    "CRITICAL": "ESCALATE",
}

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "risk_model.joblib"
DEFAULT_METADATA_PATH = DEFAULT_MODEL_DIR / "risk_model_metadata.json"


@dataclass
class RiskFeatures:
    """9-dimensional surveillance feature vector contract."""
    violence_probability: float = 0.0
    abnormal_activity_score: float = 0.0
    fall_detected: int = 0
    pose_distortion_score: float = 0.0
    movement_velocity_max: float = 0.0
    movement_acceleration_max: float = 0.0
    person_count: int = 0
    event_duration_seconds: float = 0.0
    tracking_interaction_count: int = 0
    # Additional metadata & attribution fields
    night_flag: float = 0.0
    zone_sensitivity: float = 1.0
    action_mode: str = "optical_flow_fallback"
    contributing_detectors: List[str] = field(default_factory=list)
    female_safety_category: str = "NORMAL_ACTIVITY"
    female_safety_alert_level: str = "LOW"
    female_safety_confidence: float = 0.0
    female_safety_factors: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.violence_probability = max(0.0, min(1.0, float(self.violence_probability)))
        self.abnormal_activity_score = max(0.0, min(1.0, float(self.abnormal_activity_score)))
        self.fall_detected = 1 if int(self.fall_detected) > 0 else 0
        self.pose_distortion_score = max(0.0, min(1.0, float(self.pose_distortion_score)))
        self.movement_velocity_max = max(0.0, float(self.movement_velocity_max))
        self.movement_acceleration_max = max(0.0, float(self.movement_acceleration_max))
        self.person_count = max(0, int(self.person_count))
        self.event_duration_seconds = max(0.0, float(self.event_duration_seconds))
        self.tracking_interaction_count = max(0, int(self.tracking_interaction_count))
        self.night_flag = float(self.night_flag)
        self.zone_sensitivity = float(self.zone_sensitivity)

    # 9-dimensional surveillance feature vector property aliases
    @property
    def motion_intensity(self) -> float:
        return self.movement_velocity_max

    @property
    def iou_overlap(self) -> int:
        return self.tracking_interaction_count

    @property
    def pose_asymmetry(self) -> float:
        return self.pose_distortion_score

    @property
    def optical_flow_mag(self) -> float:
        return self.violence_probability

    @property
    def dwell_time(self) -> float:
        return self.event_duration_seconds

    @property
    def loitering_score(self) -> float:
        return self.abnormal_activity_score

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.violence_probability,
            self.abnormal_activity_score,
            float(self.fall_detected),
            self.pose_distortion_score,
            self.movement_velocity_max,
            self.movement_acceleration_max,
            float(self.person_count),
            self.event_duration_seconds,
            float(self.tracking_interaction_count),
        ], dtype=np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RiskFeatures:
        # Support both standard kinematic/behavioural names and surveillance 9-D aliases
        v_prob = data.get("violence_probability", data.get("optical_flow_mag", 0.0))
        abn = data.get("abnormal_activity_score", data.get("loitering_score", 0.0))
        pose_dist = data.get("pose_distortion_score", data.get("pose_asymmetry", 0.0))
        vel = data.get("movement_velocity_max", data.get("motion_intensity", 0.0))
        p_cnt = data.get("person_count", 0)
        dur = data.get("event_duration_seconds", data.get("dwell_time", 0.0))
        inter = data.get("tracking_interaction_count", data.get("iou_overlap", 0))
        night = data.get("night_flag", 0.0)
        zone = data.get("zone_sensitivity", 1.0)
        act_mode = data.get("action_mode", "optical_flow_fallback")
        contrib = data.get("contributing_detectors", [])
        fs_cat = data.get("female_safety_category", "NORMAL_ACTIVITY")
        fs_lvl = data.get("female_safety_alert_level", "LOW")
        fs_conf = float(data.get("female_safety_confidence", 0.0))
        fs_factors = data.get("female_safety_factors", [])
        return cls(
            violence_probability=float(v_prob),
            abnormal_activity_score=float(abn),
            fall_detected=int(data.get("fall_detected", 0)),
            pose_distortion_score=float(pose_dist),
            movement_velocity_max=float(vel),
            movement_acceleration_max=float(data.get("movement_acceleration_max", 0.0)),
            person_count=int(p_cnt),
            event_duration_seconds=float(dur),
            tracking_interaction_count=int(inter),
            night_flag=float(night),
            zone_sensitivity=float(zone),
            action_mode=str(act_mode),
            contributing_detectors=list(contrib) if isinstance(contrib, list) else [],
            female_safety_category=str(fs_cat),
            female_safety_alert_level=str(fs_lvl),
            female_safety_confidence=float(fs_conf),
            female_safety_factors=list(fs_factors) if isinstance(fs_factors, list) else [],
        )

    @classmethod
    def from_cv_result(cls, result: Any, event_duration: float = 0.0) -> RiskFeatures:
        """Extract features from a DetectionResult, FrameInferenceResult, or dictionary."""
        if isinstance(result, dict):
            return cls.from_dict(result)

        violence = getattr(result, "violence_probability", 0.0)
        abnormal = getattr(result, "abnormal_activity_score", 0.0)
        fall_alert = getattr(result, "fall_alert", False)

        detections = getattr(result, "detections", [])
        person_count = getattr(result, "person_count", len(detections))

        max_vel = 0.0
        max_acc = 0.0
        max_pose_distortion = 0.0
        fall_detected = 1 if fall_alert else 0

        contributing = ["yolo"]
        if getattr(result, "tracks", None) or getattr(result, "detections", None):
            contributing.append("bytetrack")

        for d in detections:
            # Check pose
            p = getattr(d, "pose", None)
            if isinstance(p, dict):
                max_pose_distortion = max(max_pose_distortion, float(p.get("fall_indicator", 0.0)))
                if p.get("is_fall"):
                    fall_detected = 1
                if "yolo_pose" not in contributing:
                    contributing.append("yolo_pose")
            elif p is not None:
                max_pose_distortion = max(max_pose_distortion, getattr(p, "fall_indicator", 0.0))
                if getattr(p, "is_fall", False):
                    fall_detected = 1
                if "yolo_pose" not in contributing:
                    contributing.append("yolo_pose")

            # Check movement
            m = getattr(d, "movement", None)
            if isinstance(m, dict):
                max_vel = max(max_vel, float(m.get("velocity", 0.0)))
                max_acc = max(max_acc, float(m.get("acceleration", 0.0)))
            elif m is not None:
                max_vel = max(max_vel, getattr(m, "velocity", 0.0))
                max_acc = max(max_acc, getattr(m, "acceleration", 0.0))

        # Action mode and temporal action detector attribution
        action_mode = getattr(result, "action_mode", "optical_flow_fallback")
        if action_mode == "videomae_transformer":
            contributing.append("videomae_transformer")
        else:
            contributing.append("optical_flow")

        # Spatial interaction: count detections in close proximity (< 120 px)
        interaction_count = 0
        if len(detections) >= 2:
            centroids = []
            for d in detections:
                bbox = getattr(d, "bbox", None)
                if bbox and len(bbox) == 4:
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                    centroids.append((cx, cy))
            for i in range(len(centroids)):
                for j in range(i + 1, len(centroids)):
                    c1, c2 = centroids[i], centroids[j]
                    dist = ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5
                    if dist < 120.0:
                        interaction_count += 1

        # Female safety assessment integration
        fs = getattr(result, "female_safety", None) or (result.get("female_safety") if isinstance(result, dict) else None)
        fs_cat = "NORMAL_ACTIVITY"
        fs_lvl = "LOW"
        fs_conf = 0.0
        fs_factors = []
        if fs is not None:
            if hasattr(fs, "to_dict"):
                fs_d = fs.to_dict()
            elif isinstance(fs, dict):
                fs_d = fs
            else:
                fs_d = {}
            fs_cat = fs_d.get("category", "NORMAL_ACTIVITY")
            fs_lvl = fs_d.get("alert_level", "LOW")
            fs_conf = float(fs_d.get("confidence", 0.0))
            fs_factors = list(fs_d.get("explainability_factors", []))
            if "female_safety_analyzer" not in contributing:
                contributing.append("female_safety_analyzer")

        return cls(
            violence_probability=violence,
            abnormal_activity_score=abnormal,
            fall_detected=fall_detected,
            pose_distortion_score=max_pose_distortion,
            movement_velocity_max=max_vel,
            movement_acceleration_max=max_acc,
            person_count=person_count,
            event_duration_seconds=event_duration,
            tracking_interaction_count=interaction_count,
            action_mode=action_mode,
            contributing_detectors=contributing,
            female_safety_category=str(fs_cat),
            female_safety_alert_level=str(fs_lvl),
            female_safety_confidence=float(fs_conf),
            female_safety_factors=list(fs_factors),
        )


def determine_event_label(features: RiskFeatures, risk_level: str) -> str:
    """Infer an intuitive surveillance event title based on dominant features.

    SURVEILLANCE & TRIAGE RULES:
    1. Female Safety threats (Forced restraint, dragging, group intimidation, pursuit, etc.)
       take precedence when elevated.
    2. Multi-person physical violence:
       features.person_count >= 2 with spatial interaction and violence_probability >= 0.50.
    3. Other genuine violence scenarios (Requirement 4):
       Merged-box ground brawl / physical assault / weapon violence where multiple high-intensity
       physical indicators corroborate (violence_prob >= 0.70, velocity >= 15.0, accel >= 10.0,
       abnormal_activity >= 0.60, pose_distortion >= 0.50 or duration >= 2.0s).
    4. Normal sitting, walking, ordinary hand gestures, hugs, handshakes NEVER trigger physical violence.
    5. Loitering (features.abnormal_activity_score) CANNOT become physical violence.
    """
    if features.female_safety_alert_level in ("HIGH", "CRITICAL"):
        fs_cat = features.female_safety_category
        fs_map = {
            "FORCED_RESTRAINT": "Forced Restraint / Physical Grasping",
            "FORCED_DRAGGING": "Forced Dragging / Abduction Threat",
            "GROUP_INTIMIDATION": "Group Intimidation / Encirclement",
            "COERCIVE_BEHAVIOUR": "Coercive Behavior / Intrusive Approach",
            "BLOCKED_ESCAPE": "Cornering / Blocked Escape Route",
            "PURSUIT": "Active Pursuit / Stalking Motion",
            "PHYSICAL_ASSAULT": "Physical Assault / Interpersonal Violence",
            "POSSIBLE_SEXUAL_VIOLENCE": "Severe Threat / Possible Sexual Violence Alert",
        }
        if fs_cat in fs_map:
            return fs_map[fs_cat]
    elif features.female_safety_alert_level == "MEDIUM":
        fs_cat = features.female_safety_category
        if fs_cat in ("UNWANTED_INTERACTION", "HARASSMENT_RISK"):
            return "Potential Harassment / Unwanted Interaction"
    is_multi_person_violence = (
        features.violence_probability >= 0.50
        and features.person_count >= 2
        and (features.tracking_interaction_count >= 1 or features.person_count >= 3)
    )

    is_corroborated_single_target_violence = (
        features.violence_probability >= 0.70
        and features.movement_velocity_max >= 15.0
        and features.movement_acceleration_max >= 10.0
        and features.abnormal_activity_score >= 0.60
        and (features.pose_distortion_score >= 0.50 or features.event_duration_seconds >= 2.0)
    )

    if is_multi_person_violence or is_corroborated_single_target_violence:
        return "Potential Physical Violence"
    elif features.fall_detected == 1 or features.pose_distortion_score >= 0.65:
        return "Sudden Fall / Medical Distress"
    elif features.tracking_interaction_count >= 3 and features.person_count >= 3:
        return "Crowd Altercation / Proximity Cluster"
    elif features.abnormal_activity_score >= 0.55:
        return "Abnormal Motion / Suspicious Behavior"
    elif features.person_count <= 1 and (features.violence_probability >= 0.35 or features.movement_velocity_max >= 15.0):
        # Single person high movement or motion spike is abnormal motion, never physical violence
        return "Abnormal Motion / Suspicious Behavior"
    elif risk_level == "CRITICAL":
        return "High Threat Incident / Emergency Escalation"
    elif risk_level == "HIGH":
        return "Elevated Risk Anomaly"
    elif risk_level == "MEDIUM" or features.abnormal_activity_score >= 0.35:
        return "Suspicious Activity / Loitering"
    else:
        return "Routine Surveillance / Normal Activity"


class RiskEngine:
    """
    XGBoost / GradientBoosting Risk Classification Engine.
    Enforces clear status tracking (`is_trained: bool`) and mandatory human verification.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        allow_untrained_fallback: bool = False,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.allow_untrained_fallback = allow_untrained_fallback
        self.model: Any = None
        self.model_type: str = "untrained"
        self.model_status: str = "untrained"
        self.is_trained: bool = False
        self.classes: List[str] = list(RISK_LEVELS)
        self.metadata: Dict[str, Any] = {}
        self.load_model_if_exists()

    def load_model_if_exists(self) -> bool:
        """Attempt to load saved weights. Returns True if model loaded, False otherwise."""
        if self.model_path.is_file():
            try:
                data = joblib.load(self.model_path)
                if isinstance(data, dict) and "model" in data:
                    self.model = data["model"]
                    self.classes = data.get("classes", list(RISK_LEVELS))
                    self.model_type = data.get("model_type", "gradient_boosting")
                    self.is_trained = bool(data.get("is_trained", True))
                    self.metadata = data.get("metadata", {})
                    self.model_status = data.get("model_status", self.metadata.get("model_status", "experimental/baseline"))
                else:
                    self.model = data
                    self.classes = getattr(data, "classes_", list(RISK_LEVELS))
                    self.model_type = "xgboost" if HAS_XGBOOST and isinstance(data, xgb.XGBClassifier) else "gradient_boosting"
                    self.is_trained = True
                    self.model_status = "experimental/baseline"

                # Check accompanying JSON metadata if present
                meta_file = self.model_path.parent / "risk_model_metadata.json"
                if meta_file.is_file() and not self.metadata:
                    try:
                        self.metadata = json.loads(meta_file.read_text(encoding="utf-8"))
                        self.model_status = self.metadata.get("model_status", self.model_status)
                    except Exception:
                        pass

                logger.info("Loaded trained risk model from %s (type=%s, status=%s)", self.model_path, self.model_type, self.model_status)
                return True
            except Exception as exc:
                logger.warning("Failed to load risk model from %s: %s", self.model_path, exc)
                self.is_trained = False
                self.model = None
                self.model_type = "untrained"
                self.model_status = "untrained"
                return False
        self.is_trained = False
        self.model = None
        self.model_type = "untrained"
        self.model_status = "untrained"
        return False

    def classify(
        self,
        features: Optional[Union[RiskFeatures, Dict[str, Any], Sequence[float]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Classify risk from 9-dimensional surveillance features.

        Supports passing RiskFeatures, dict, 9-element list/array, or kwargs.

        Returns structured incident output:
        {
          "event": "Potential Physical Violence",
          "risk_level": "HIGH",
          "confidence": 0.94,
          "person_count": 3,
          "action": "SEND_ALERT",
          "human_verification": True
        }
        """
        # Support kwargs directly
        if features is None and kwargs:
            feat = RiskFeatures.from_dict(kwargs)
        elif isinstance(features, RiskFeatures):
            feat = features
        elif isinstance(features, dict):
            feat = RiskFeatures.from_dict(features)
        elif isinstance(features, (list, tuple, np.ndarray)):
            if len(features) != 9:
                raise ValueError(f"Feature vector must have exactly 9 elements, got {len(features)}")
            feat = RiskFeatures(
                violence_probability=float(features[0]),
                abnormal_activity_score=float(features[1]),
                fall_detected=int(features[2]),
                pose_distortion_score=float(features[3]),
                movement_velocity_max=float(features[4]),
                movement_acceleration_max=float(features[5]),
                person_count=int(features[6]),
                event_duration_seconds=float(features[7]),
                tracking_interaction_count=int(features[8]),
            )
        else:
            raise TypeError(f"Unsupported features type: {type(features)}")

        # Check trained state
        if not self.is_trained or self.model is None:
            if not self.allow_untrained_fallback:
                raise RuntimeError(
                    f"Risk classification model is untrained. No valid weights found at {self.model_path}. "
                    "Run 'python backend/train_risk_model.py' to produce a production model."
                )
            # Safe untrained heuristic fallback
            return self._heuristic_classify(feat)

        # Run inference through ML model
        X = feat.to_vector().reshape(1, -1)
        try:
            probabilities = self.model.predict_proba(X)[0]
            pred_idx = int(np.argmax(probabilities))
            risk_level = self.classes[pred_idx]
            confidence = float(probabilities[pred_idx])
        except Exception as exc:
            logger.error("Model prediction failed: %s", exc)
            if self.allow_untrained_fallback:
                return self._heuristic_classify(feat)
            raise RuntimeError(f"Risk model inference error: {exc}") from exc

        # Hardening check for single-person false positives vs genuine multi-factor emergencies:
        # 1. Experimental XGBoost/GradientBoosting predictions must NEVER independently trigger a CRITICAL alert.
        #    A CRITICAL classification requires corroboration by ground-truth physical indicators.
        if risk_level == "CRITICAL" and (self.model_status.startswith("experimental") or not self.is_trained):
            has_corroborated_critical = (
                (feat.person_count >= 2 and feat.tracking_interaction_count >= 1 and (feat.movement_velocity_max >= 10.0 or feat.violence_probability >= 0.60))
                or (feat.fall_detected == 1 and feat.pose_distortion_score >= 0.65)
                or (feat.person_count >= 4 and feat.tracking_interaction_count >= 3 and feat.movement_velocity_max >= 12.0)
                or (feat.violence_probability >= 0.70 and feat.movement_velocity_max >= 15.0 and feat.movement_acceleration_max >= 10.0 and feat.abnormal_activity_score >= 0.60)
            )
            if not has_corroborated_critical:
                # Experimental model cannot independently escalate to CRITICAL; cap at HIGH with mandatory operator verification
                risk_level = "HIGH"
                confidence = min(0.92, confidence)

        # 2. Single individual (person_count <= 1) recalibration:
        #    Optical flow noise or ordinary motion cannot trigger CRITICAL/HIGH without corroborated signals.
        is_corroborated_single_violence = (
            feat.violence_probability >= 0.70
            and feat.movement_velocity_max >= 15.0
            and feat.movement_acceleration_max >= 10.0
            and feat.abnormal_activity_score >= 0.60
            and (feat.pose_distortion_score >= 0.50 or feat.event_duration_seconds >= 2.0)
        )
        if feat.person_count <= 1 and not is_corroborated_single_violence:
            if risk_level == "CRITICAL" and feat.fall_detected == 0:
                if feat.abnormal_activity_score >= 0.55 or feat.movement_velocity_max >= 20.0:
                    risk_level = "HIGH"
                elif feat.abnormal_activity_score >= 0.30:
                    risk_level = "MEDIUM"
                else:
                    risk_level = "LOW"
                    confidence = max(0.60, 1.0 - min(0.34, feat.violence_probability))

        # Female safety graduated alert integration
        if feat.female_safety_alert_level == "CRITICAL":
            risk_level = "CRITICAL"
            confidence = max(confidence, feat.female_safety_confidence or 0.90)
        elif feat.female_safety_alert_level == "HIGH":
            if risk_level != "CRITICAL":
                risk_level = "HIGH"
                confidence = max(confidence, feat.female_safety_confidence or 0.85)
        elif feat.female_safety_alert_level == "MEDIUM":
            if risk_level == "LOW":
                risk_level = "MEDIUM"
                confidence = max(confidence, feat.female_safety_confidence or 0.75)

        event_label = determine_event_label(feat, risk_level)

        # Safety override: if violence was labeled for person_count < 2, ensure it meets the corroborated violent altercation threshold
        if feat.person_count < 2 and "violence" in event_label.lower() and not is_corroborated_single_violence:
            if feat.fall_detected == 1:
                event_label = "Sudden Fall / Medical Distress"
            elif feat.abnormal_activity_score >= 0.40 or feat.movement_velocity_max >= 15.0:
                event_label = "Abnormal Motion / Suspicious Behavior"
            elif risk_level == "MEDIUM":
                event_label = "Suspicious Activity / Loitering"
            else:
                event_label = "Routine Surveillance / Normal Activity"

        # Guardrail: Normal social activity, hugs, handshakes must NEVER trigger violence alerts
        if feat.female_safety_category == "NORMAL_ACTIVITY" and feat.violence_probability < 0.50 and feat.movement_velocity_max < 15.0 and feat.person_count <= 2:
            if "violence" in event_label.lower():
                event_label = "Routine Surveillance / Normal Activity"
                risk_level = "LOW"

        # Determine action recommendation
        action = ACTION_MAP.get(risk_level, "MONITOR")

        # Crucial Rule: Always flag human_verification: True before emergency escalation
        # and for high/critical security alert dispatches
        human_verification = True if (action in ("ESCALATE", "SEND_ALERT") or risk_level in ("HIGH", "CRITICAL")) else False

        contributing = self._resolve_contributing_models(feat, is_ml_prediction=True)

        return {
            "event": event_label,
            "risk_level": risk_level,
            "confidence": round(confidence, 4),
            "person_count": feat.person_count,
            "action": action,
            "human_verification": human_verification,
            "contributing_models": contributing,
        }

    def _resolve_contributing_models(self, feat: RiskFeatures, is_ml_prediction: bool = True) -> List[str]:
        """Determine all vision and ML models contributing to this inference decision."""
        models: List[str] = list(getattr(feat, "contributing_detectors", []))
        if not models:
            models = ["yolo", "bytetrack"]
            if feat.pose_distortion_score > 0 or feat.fall_detected:
                models.append("yolo_pose")
            if getattr(feat, "action_mode", "") == "videomae_transformer":
                models.append("videomae_transformer")
            else:
                models.append("optical_flow")

        if is_ml_prediction and self.is_trained and self.model is not None:
            if "xgb" in self.model_type.lower():
                models.append("xgboost")
            else:
                models.append("gradient_boosting")
        else:
            models.append("heuristic_rules")

        seen = set()
        deduped = []
        for m in models:
            if m not in seen:
                seen.add(m)
                deduped.append(m)
        return deduped

    def _heuristic_classify(self, feat: RiskFeatures) -> Dict[str, Any]:
        """Transparent heuristic evaluation for testing or when model is clearly marked untrained."""
        # For a single person (person_count <= 1), optical flow bursts or motion cannot represent physical violence.
        # Cap effective violence probability to < 0.35 to prevent false critical alarms.
        eff_violence = min(0.34, feat.violence_probability) if feat.person_count <= 1 else feat.violence_probability

        score = (
            eff_violence * 0.40
            + feat.abnormal_activity_score * 0.25
            + float(feat.fall_detected) * 0.20
            + feat.pose_distortion_score * 0.15
            + min(1.0, feat.movement_velocity_max / 25.0) * 0.10
            + min(1.0, feat.tracking_interaction_count / 5.0) * 0.10
        )
        # CRITICAL risk level requires genuine corroborated emergency.
        # Optical flow bursts or uncorroborated single-stream spikes cannot trigger CRITICAL.
        is_corroborated_single_violence = (
            feat.violence_probability >= 0.70
            and feat.movement_velocity_max >= 15.0
            and feat.movement_acceleration_max >= 10.0
            and feat.abnormal_activity_score >= 0.60
            and (feat.pose_distortion_score >= 0.50 or feat.event_duration_seconds >= 2.0)
        )
        if (feat.person_count >= 2 and feat.tracking_interaction_count >= 1 and (score >= 0.75 or feat.violence_probability >= 0.85)) \
           or (is_corroborated_single_violence and score >= 0.80):
            risk_level = "CRITICAL"
            confidence = min(0.99, max(0.85, score))
        elif score >= 0.75 or is_corroborated_single_violence:
            # High severity for single person (e.g., severe fall/medical distress, major anomaly, or corroborated violent altercation)
            risk_level = "HIGH"
            confidence = min(0.95, max(0.75, score))
        elif score >= 0.50 or (feat.person_count >= 2 and feat.violence_probability >= 0.55) or feat.fall_detected == 1:
            risk_level = "HIGH"
            confidence = min(0.95, max(0.70, score))
        elif score >= 0.25 or feat.abnormal_activity_score >= 0.35:
            risk_level = "MEDIUM"
            confidence = min(0.85, max(0.55, score))
        else:
            risk_level = "LOW"
            confidence = max(0.60, 1.0 - score)

        # Female safety graduated alert integration
        if feat.female_safety_alert_level == "CRITICAL":
            risk_level = "CRITICAL"
            confidence = max(confidence, feat.female_safety_confidence or 0.90)
        elif feat.female_safety_alert_level == "HIGH":
            if risk_level != "CRITICAL":
                risk_level = "HIGH"
                confidence = max(confidence, feat.female_safety_confidence or 0.85)
        elif feat.female_safety_alert_level == "MEDIUM":
            if risk_level == "LOW":
                risk_level = "MEDIUM"
                confidence = max(confidence, feat.female_safety_confidence or 0.75)

        event_label = determine_event_label(feat, risk_level)

        # Safety override: if violence was labeled for person_count < 2, ensure it meets the corroborated violent altercation threshold
        if feat.person_count < 2 and "violence" in event_label.lower() and not is_corroborated_single_violence:
            if feat.fall_detected == 1:
                event_label = "Sudden Fall / Medical Distress"
            elif feat.abnormal_activity_score >= 0.40 or feat.movement_velocity_max >= 15.0:
                event_label = "Abnormal Motion / Suspicious Behavior"
            elif risk_level == "MEDIUM":
                event_label = "Suspicious Activity / Loitering"
            else:
                event_label = "Routine Surveillance / Normal Activity"

        # Guardrail: Normal social activity, hugs, handshakes must NEVER trigger violence alerts
        if feat.female_safety_category == "NORMAL_ACTIVITY" and feat.violence_probability < 0.50 and feat.movement_velocity_max < 15.0 and feat.person_count <= 2:
            if "violence" in event_label.lower():
                event_label = "Routine Surveillance / Normal Activity"
                risk_level = "LOW"

        action = ACTION_MAP.get(risk_level, "MONITOR")
        human_verification = True if (action in ("ESCALATE", "SEND_ALERT") or risk_level in ("HIGH", "CRITICAL")) else False

        contributing = self._resolve_contributing_models(feat, is_ml_prediction=False)

        return {
            "event": event_label,
            "risk_level": risk_level,
            "confidence": round(float(confidence), 4),
            "person_count": feat.person_count,
            "action": action,
            "human_verification": human_verification,
            "contributing_models": contributing,
            "_is_trained": False,
        }

    def predict_proba(
        self, features: Union[RiskFeatures, Dict[str, Any], Sequence[float], np.ndarray]
    ) -> Dict[str, float]:
        """Return probability distribution across risk classes."""
        if isinstance(features, RiskFeatures):
            vec = features.to_vector()
        elif isinstance(features, dict):
            vec = RiskFeatures.from_dict(features).to_vector()
        else:
            vec = np.asarray(features, dtype=np.float32)

        if vec.ndim == 1:
            vec = vec.reshape(1, -1)

        if self.model is not None and hasattr(self.model, "predict_proba"):
            try:
                probs = self.model.predict_proba(vec)[0]
                classes = getattr(self.model, "classes_", RISK_LEVELS)
                return {str(cls): float(p) for cls, p in zip(classes, probs)}
            except Exception as e:
                logger.debug(f"predict_proba error: {e}")

        # Fallback distribution based on classify
        res = self.classify(features if isinstance(features, (RiskFeatures, dict)) else None)
        lvl = res.get("risk_level", "LOW")
        return {k: (0.75 if k == lvl else 0.25 / 3) for k in RISK_LEVELS}

    def predict(
        self, features: Union[RiskFeatures, Dict[str, Any], Sequence[float], np.ndarray]
    ) -> str:
        """Return single predicted risk level string."""
        res = self.classify(features)
        return str(res.get("risk_level", "LOW"))
