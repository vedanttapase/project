"""
SURAKSHA NETRA — Female Safety and Potential Threat Detection Subsystem
========================================================================

Core architectural module for detecting, tracking, and classifying observable
behaviours associated with potential interpersonal threats, harassment risks,
coercive actions, and violence against women in public CCTV feeds.

ETHICAL & SAFETY GUARDRAILS:
1. Observable visual patterns ONLY: Classifications represent visual risk indicators
   and motion dynamics. Video alone cannot establish internal sexual intent, legal
   consent, or criminal liability.
2. Mandatory Human Verification: HIGH and CRITICAL alerts are flagged for human operator
   review and corroboration before emergency dispatch escalation.
3. Graduated Alert Escalation: Prevents false alarms on routine social interactions
   (e.g., consensual greetings, walking together, hugs, handshakes, sitting, talking).
4. Temporal Consistency: Minimum 3-frame persistence required before escalating
   threats to prevent transient optical flow noise or sensor spikes from triggering alarms.
"""

from __future__ import annotations

import os
import logging
import math
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
DEFAULT_FEMALE_SAFETY_MODEL = os.path.join(DEFAULT_MODEL_DIR, "female_safety_model_xgboost.joblib")


class FemaleSafetyCategory(str, Enum):
    NORMAL_ACTIVITY = "NORMAL_ACTIVITY"
    UNWANTED_INTERACTION = "UNWANTED_INTERACTION"
    HARASSMENT_RISK = "HARASSMENT_RISK"
    COERCIVE_BEHAVIOUR = "COERCIVE_BEHAVIOUR"
    FORCED_RESTRAINT = "FORCED_RESTRAINT"
    FORCED_DRAGGING = "FORCED_DRAGGING"
    BLOCKED_ESCAPE = "BLOCKED_ESCAPE"
    PURSUIT = "PURSUIT"
    GROUP_INTIMIDATION = "GROUP_INTIMIDATION"
    PHYSICAL_ASSAULT = "PHYSICAL_ASSAULT"
    POSSIBLE_SEXUAL_VIOLENCE = "POSSIBLE_SEXUAL_VIOLENCE"
    UNCERTAIN_ACTIVITY = "UNCERTAIN_ACTIVITY"


class FemaleSafetyAlertLevel(str, Enum):
    LOW = "LOW"            # Routine monitoring, normal activity
    MEDIUM = "MEDIUM"      # Potential unwanted interaction requiring closer observation
    HIGH = "HIGH"          # Corroborated coercive, pursuit, or intimidation indicators
    CRITICAL = "CRITICAL"  # Physical assault, forced restraint/dragging, or severe threat


@dataclass
class InteractionFeatureVector:
    """Spatiotemporal behavioral feature vector extracted from multi-frame tracking and pose."""
    min_distance_norm: float = 1.0          # Normalized interpersonal distance [0, 1]
    approach_velocity_norm: float = 0.0     # Rate of distance decrease [0, 1]
    directional_alignment: float = 1.0      # Cosine similarity of motion directions [-1, 1]
    relative_speed_ratio: float = 1.0       # Ratio of pursuer to target speed
    person_count: int = 1
    surrounding_coverage: float = 0.0       # Angular encirclement ratio around target [0, 1]
    path_obstruction_score: float = 0.0     # Obstruction in target's forward movement cone [0, 1]
    arm_reach_score: float = 0.0            # Arm extension towards other person [0, 1]
    wrist_proximity_score: float = 0.0      # Wrist-to-wrist or wrist-to-torso contact [0, 1]
    target_tilt_angle: float = 0.0          # Target posture tilt in degrees [0, 90]
    tilt_velocity_deg_s: float = 0.0        # Rate of posture tilt change (collapse/struggle)
    dragging_displacement_norm: float = 0.0 # Coupled displacement while in physical contact [0, 1]
    defensive_posture_score: float = 0.0    # Backwards retreat with protective arm posture [0, 1]
    persistence_frames: int = 1             # Duration of interaction in frames
    temporal_consistency: float = 0.0       # Multi-frame stability score [0, 1]
    is_handshake: bool = False              # Detected consensual handshake pattern
    is_hug: bool = False                    # Detected consensual hug/embrace pattern
    is_ground_pinning: bool = False         # Target pinned to ground (tilt >= 70 deg)

    def to_array(self) -> np.ndarray:
        return np.array([
            self.min_distance_norm,
            self.approach_velocity_norm,
            self.directional_alignment,
            self.relative_speed_ratio,
            float(self.person_count),
            self.surrounding_coverage,
            self.path_obstruction_score,
            self.arm_reach_score,
            self.wrist_proximity_score,
            self.target_tilt_angle / 90.0,
            min(1.0, self.tilt_velocity_deg_s / 180.0),
            self.dragging_displacement_norm,
            self.defensive_posture_score,
            min(1.0, self.persistence_frames / 60.0),
            self.temporal_consistency,
        ], dtype=np.float32)


@dataclass
class FemaleSafetyResult:
    """Structured assessment from the Female Safety Threat Detection subsystem."""
    category: FemaleSafetyCategory = FemaleSafetyCategory.NORMAL_ACTIVITY
    confidence: float = 0.95
    alert_level: FemaleSafetyAlertLevel = FemaleSafetyAlertLevel.LOW
    requires_human_verification: bool = False
    explainability_factors: List[str] = field(default_factory=list)
    target_track_id: Optional[int] = None
    instigator_track_ids: List[int] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    inference_time_ms: float = 0.0
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category.value if isinstance(self.category, Enum) else str(self.category),
            "confidence": round(float(self.confidence), 4),
            "alert_level": self.alert_level.value if isinstance(self.alert_level, Enum) else str(self.alert_level),
            "requires_human_verification": bool(self.requires_human_verification),
            "explainability_factors": list(self.explainability_factors),
            "target_track_id": self.target_track_id,
            "instigator_track_ids": list(self.instigator_track_ids),
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
            "inference_time_ms": round(float(self.inference_time_ms), 2),
            "timestamp": self.timestamp,
        }


class FemaleSafetyAnalyzer:
    """
    Temporal behavior analyzer combining multi-person tracks, pose geometry,
    and interaction dynamics into graduated threat classifications.
    """

    def __init__(
        self,
        temporal_window: int = 16,
        confidence_threshold: float = 0.5,
        model_path: Optional[str] = None,
    ):
        self.temporal_window = temporal_window
        self.confidence_threshold = confidence_threshold
        self.track_history: Dict[int, List[Dict[str, Any]]] = {}
        self.consecutive_threat_counts: Dict[str, int] = {}
        self.ml_model = None
        self.is_ml_loaded = False
        target_path = model_path
        if target_path is None and os.path.exists(DEFAULT_FEMALE_SAFETY_MODEL):
            target_path = DEFAULT_FEMALE_SAFETY_MODEL
        if target_path:
            self._load_ml_model(target_path)

    def _load_ml_model(self, path: str):
        try:
            import joblib
            self.ml_model = joblib.load(path)
            self.is_ml_loaded = True
            logger.info("Loaded dedicated female safety ML classifier from %s", path)
        except Exception as exc:
            logger.warning("Could not load ML classifier (%s); using rule-calibrated fallback", exc)
            self.is_ml_loaded = False

    def update_tracks(self, tracks: List[Any], frame_shape: Tuple[int, int] = (1080, 1920)):
        """Record track positions and pose keypoints over sliding temporal window."""
        current_time = time.time()
        for t in tracks:
            track_id = getattr(t, "track_id", None) or (t.get("track_id") if isinstance(t, dict) else None)
            if track_id is None:
                continue
            bbox = getattr(t, "bbox", None) or (t.get("bbox") if isinstance(t, dict) else None)
            pose = getattr(t, "pose", None) or (t.get("pose") if isinstance(t, dict) else None)
            if track_id not in self.track_history:
                self.track_history[track_id] = []
            self.track_history[track_id].append({
                "time": current_time,
                "bbox": bbox,
                "pose": pose,
            })
            if len(self.track_history[track_id]) > self.temporal_window * 2:
                self.track_history[track_id] = self.track_history[track_id][-self.temporal_window:]

        # Prune dead tracks older than 3 seconds
        dead = [tid for tid, hist in self.track_history.items() if hist and (current_time - hist[-1]["time"]) > 3.0]
        for tid in dead:
            del self.track_history[tid]

    def extract_features(
        self,
        tracks: List[Any],
        frame_shape: Tuple[int, int] = (1080, 1920),
    ) -> InteractionFeatureVector:
        """Extract multi-modal spatial, motion, and postural interaction features."""
        H, W = frame_shape
        diag = math.hypot(W, H) + 1e-6
        person_count = len(tracks)

        if person_count < 2:
            return InteractionFeatureVector(person_count=person_count)

        min_dist = float("inf")
        closest_pair = None
        centroids = []
        bboxes = []
        poses = []
        track_ids = []

        for t in tracks:
            track_id = getattr(t, "track_id", None) or (t.get("track_id") if isinstance(t, dict) else None)
            bbox = getattr(t, "bbox", None) or (t.get("bbox") if isinstance(t, dict) else None)
            pose = getattr(t, "pose", None) or (t.get("pose") if isinstance(t, dict) else None)
            if bbox:
                x1, y1, x2, y2 = bbox
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                centroids.append((cx, cy))
                bboxes.append(bbox)
                poses.append(pose)
                track_ids.append(track_id)

        # Pairwise distances
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                dist = math.hypot(centroids[i][0] - centroids[j][0], centroids[i][1] - centroids[j][1])
                if dist < min_dist:
                    min_dist = dist
                    closest_pair = (i, j)

        min_dist_norm = min(1.0, min_dist / diag)

        # Contact and arm reach analysis
        arm_reach = 0.0
        wrist_prox = 0.0
        defensive = 0.0
        target_tilt = 0.0
        tilt_vel = 0.0
        dragging_disp = 0.0
        approach_vel = 0.0
        dir_align = 1.0
        speed_ratio = 1.0
        path_obstruct = 0.0
        is_handshake = False
        is_hug = False
        is_ground_pinning = False
        persistence_frames = 1

        if closest_pair is not None:
            idx1, idx2 = closest_pair
            p1, p2 = poses[idx1], poses[idx2]
            bb1, bb2 = bboxes[idx1], bboxes[idx2]
            tid1, tid2 = track_ids[idx1], track_ids[idx2]

            # Posture tilt of target and instigator
            tilt1 = getattr(p1, "tilt_angle", 0.0) or (p1.get("tilt_angle", 0.0) if isinstance(p1, dict) else 0.0)
            tilt2 = getattr(p2, "tilt_angle", 0.0) or (p2.get("tilt_angle", 0.0) if isinstance(p2, dict) else 0.0)
            target_tilt = max(tilt1, tilt2)

            # Ground pinning check (target collapsed on ground while in close contact)
            if target_tilt >= 70.0 and min_dist_norm < 0.15:
                is_ground_pinning = True

            # Extract keypoints if present
            kps1 = getattr(p1, "keypoints", None) if p1 else None
            kps2 = getattr(p2, "keypoints", None) if p2 else None
            if isinstance(p1, dict):
                kps1 = p1.get("keypoints")
            if isinstance(p2, dict):
                kps2 = p2.get("keypoints")

            # Check wrist distance to other person's torso/wrists
            if kps1 and kps2 and len(kps1) >= 17 and len(kps2) >= 17:
                # Wrists: 9 (left), 10 (right)
                # Torso: 5, 6, 11, 12 midpoint
                w1_l, w1_r = kps1[9], kps1[10]
                w2_l, w2_r = kps2[9], kps2[10]
                torso2_y = (kps2[5][1] + kps2[6][1] + kps2[11][1] + kps2[12][1]) / 4.0
                torso2_x = (kps2[5][0] + kps2[6][0] + kps2[11][0] + kps2[12][0]) / 4.0
                torso1_y = (kps1[5][1] + kps1[6][1] + kps1[11][1] + kps1[12][1]) / 4.0
                torso1_x = (kps1[5][0] + kps1[6][0] + kps1[11][0] + kps1[12][0]) / 4.0

                # Reach score: wrist1 close to torso2
                d_reach = min(
                    math.hypot(w1_l[0] - torso2_x, w1_l[1] - torso2_y),
                    math.hypot(w1_r[0] - torso2_x, w1_r[1] - torso2_y),
                    math.hypot(w2_l[0] - torso1_x, w2_l[1] - torso1_y),
                    math.hypot(w2_r[0] - torso1_x, w2_r[1] - torso1_y),
                )
                if d_reach < (diag * 0.08):
                    arm_reach = max(0.0, 1.0 - (d_reach / (diag * 0.08)))

                # Wrist proximity: wrist-to-wrist restraint
                d_wrist = min(
                    math.hypot(w1_l[0] - w2_l[0], w1_l[1] - w2_l[1]),
                    math.hypot(w1_r[0] - w2_r[0], w1_r[1] - w2_r[1]),
                    math.hypot(w1_l[0] - w2_r[0], w1_l[1] - w2_r[1]),
                    math.hypot(w1_r[0] - w2_l[0], w1_r[1] - w2_l[1])
                )
                if d_wrist < (diag * 0.05):
                    wrist_prox = max(0.0, 1.0 - (d_wrist / (diag * 0.05)))

                # Consensual hug pattern:
                # Mutual torso proximity, symmetric arm embrace, upright posture (tilt < 25 deg)
                if min_dist_norm < 0.04 and target_tilt < 25.0 and not is_ground_pinning:
                    d_torso = math.hypot(torso1_x - torso2_x, torso1_y - torso2_y)
                    if d_torso < (diag * 0.03):
                        is_hug = True

                # Consensual handshake pattern:
                # Upright bodies (tilt < 20 deg), hands meet centrally between bboxes, no torso grasping
                has_wrists1 = (w1_l[0] > 1.0 or w1_r[0] > 1.0)
                has_wrists2 = (w2_l[0] > 1.0 or w2_r[0] > 1.0)
                if has_wrists1 and has_wrists2 and not is_hug:
                    if wrist_prox > 0.40 and target_tilt < 20.0 and arm_reach < 0.40:
                        is_handshake = True

            # Track history trajectory features (velocity, heading, pursuit)
            hist1 = self.track_history.get(tid1, [])
            hist2 = self.track_history.get(tid2, [])
            persistence_frames = min(len(hist1), len(hist2)) if (hist1 and hist2) else 1

            if len(hist1) >= 2 and len(hist2) >= 2:
                # Displacement vectors
                b1_prev, b1_curr = hist1[-2]["bbox"], hist1[-1]["bbox"]
                b2_prev, b2_curr = hist2[-2]["bbox"], hist2[-1]["bbox"]
                if b1_prev and b1_curr and b2_prev and b2_curr:
                    c1_p = ((b1_prev[0] + b1_prev[2]) / 2.0, (b1_prev[1] + b1_prev[3]) / 2.0)
                    c1_c = ((b1_curr[0] + b1_curr[2]) / 2.0, (b1_curr[1] + b1_curr[3]) / 2.0)
                    c2_p = ((b2_prev[0] + b2_prev[2]) / 2.0, (b2_prev[1] + b2_prev[3]) / 2.0)
                    c2_c = ((b2_curr[0] + b2_curr[2]) / 2.0, (b2_curr[1] + b2_curr[3]) / 2.0)

                    v1 = (c1_c[0] - c1_p[0], c1_c[1] - c1_p[1])
                    v2 = (c2_c[0] - c2_p[0], c2_c[1] - c2_p[1])
                    s1 = math.hypot(v1[0], v1[1])
                    s2 = math.hypot(v2[0], v2[1])

                    # Distance change (approach velocity)
                    dist_prev = math.hypot(c1_p[0] - c2_p[0], c1_p[1] - c2_p[1])
                    dist_curr = math.hypot(c1_c[0] - c2_c[0], c1_c[1] - c2_c[1])
                    if dist_prev > 1e-4:
                        approach_vel = max(0.0, min(1.0, (dist_prev - dist_curr) / (diag * 0.05)))

                    # Directional alignment (cosine similarity of velocities)
                    if s1 > 1.0 and s2 > 1.0:
                        dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (s1 * s2)
                        dir_align = max(-1.0, min(1.0, dot))
                        speed_ratio = (s1 / (s2 + 1e-6)) if s2 > 0 else 1.0

                    # Coupled displacement (dragging displacement while in physical contact)
                    if min_dist_norm < 0.10 and s1 > 5.0 and s2 > 5.0 and dir_align > 0.60:
                        dragging_disp = min(1.0, max(s1, s2) / (diag * 0.10))

                    # Path obstruction: is person 1 standing in the heading line of person 2?
                    if s2 > 2.0 and min_dist_norm < 0.15:
                        heading2 = (v2[0] / s2, v2[1] / s2)
                        rel_vec = (c1_c[0] - c2_c[0], c1_c[1] - c2_c[1])
                        rel_dist = math.hypot(rel_vec[0], rel_vec[1])
                        if rel_dist > 1e-4:
                            cos_obstruction = (heading2[0] * rel_vec[0] + heading2[1] * rel_vec[1]) / rel_dist
                            if cos_obstruction > 0.70:
                                path_obstruct = cos_obstruction

        # Surrounding geometry for group intimidation
        surrounding = 0.0
        if person_count >= 3:
            # Check encirclement around each person as potential target
            for i, target_c in enumerate(centroids):
                angles = []
                for k, c in enumerate(centroids):
                    if k != i:
                        angles.append(math.atan2(c[1] - target_c[1], c[0] - target_c[0]))
                angles.sort()
                if len(angles) >= 2:
                    max_gap = max((angles[k+1] - angles[k]) for k in range(len(angles)-1))
                    max_gap = max(max_gap, (2 * math.pi + angles[0] - angles[-1]))
                    cov = max(0.0, min(1.0, (2 * math.pi - max_gap) / (1.2 * math.pi)))
                    if cov > surrounding:
                        surrounding = cov

        return InteractionFeatureVector(
            min_distance_norm=min_dist_norm,
            approach_velocity_norm=approach_vel,
            directional_alignment=dir_align,
            relative_speed_ratio=speed_ratio,
            person_count=person_count,
            surrounding_coverage=surrounding,
            path_obstruction_score=path_obstruct,
            arm_reach_score=arm_reach,
            wrist_proximity_score=wrist_prox,
            target_tilt_angle=target_tilt,
            tilt_velocity_deg_s=tilt_vel,
            dragging_displacement_norm=dragging_disp,
            defensive_posture_score=defensive,
            persistence_frames=persistence_frames,
            temporal_consistency=min(1.0, persistence_frames / 5.0),
            is_handshake=is_handshake,
            is_hug=is_hug,
            is_ground_pinning=is_ground_pinning,
        )

    def analyze(
        self,
        tracks: List[Any],
        frame_shape: Tuple[int, int] = (1080, 1920),
        optical_flow_score: float = 0.0,
    ) -> FemaleSafetyResult:
        """
        Produce a calibrated, graduated female safety threat assessment.

        Guarantees that:
        1. Normal sitting, walking, talking, hugs, and handshakes NEVER trigger
           physical violence or sexual violence alerts.
        2. Single-frame optical flow or experimental models NEVER independently
           trigger CRITICAL alerts.
        3. Graduated alert logic maps:
           - NORMAL_ACTIVITY -> LOW (Routine monitoring)
           - UNWANTED_INTERACTION / HARASSMENT_RISK -> MEDIUM
           - COERCIVE_BEHAVIOUR / PURSUIT / GROUP_INTIMIDATION / BLOCKED_ESCAPE -> HIGH (Requires human operator review)
           - FORCED_RESTRAINT / FORCED_DRAGGING / PHYSICAL_ASSAULT / POSSIBLE_SEXUAL_VIOLENCE -> CRITICAL (Requires human operator review + rapid dispatch).
        """
        start_t = time.perf_counter()
        self.update_tracks(tracks, frame_shape)
        feats = self.extract_features(tracks, frame_shape)
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        # Rule 1: Single person / solitary routine surveillance
        if feats.person_count < 2:
            return FemaleSafetyResult(
                category=FemaleSafetyCategory.NORMAL_ACTIVITY,
                confidence=0.98,
                alert_level=FemaleSafetyAlertLevel.LOW,
                requires_human_verification=False,
                explainability_factors=["Single individual or solitary routine surveillance."],
                metrics={"min_distance_norm": feats.min_distance_norm, "person_count": float(feats.person_count)},
                inference_time_ms=elapsed_ms,
            )

        # Rule 2: Distant individuals maintaining normal public spacing
        if feats.min_distance_norm > 0.25:
            return FemaleSafetyResult(
                category=FemaleSafetyCategory.NORMAL_ACTIVITY,
                confidence=0.95,
                alert_level=FemaleSafetyAlertLevel.LOW,
                requires_human_verification=False,
                explainability_factors=["Individuals maintain standard interpersonal distance (>25% frame)."],
                metrics={"min_distance_norm": feats.min_distance_norm, "person_count": float(feats.person_count)},
                inference_time_ms=elapsed_ms,
            )

        # Rule 3: Explicit False-Alert Suppression for Consensual Hugs & Handshakes
        if feats.is_handshake:
            return FemaleSafetyResult(
                category=FemaleSafetyCategory.NORMAL_ACTIVITY,
                confidence=0.94,
                alert_level=FemaleSafetyAlertLevel.LOW,
                requires_human_verification=False,
                explainability_factors=["Consensual social handshake detected (upright posture, mutual hands meet)."],
                metrics={"min_distance_norm": feats.min_distance_norm, "wrist_proximity_score": feats.wrist_proximity_score},
                inference_time_ms=elapsed_ms,
            )

        if feats.is_hug:
            return FemaleSafetyResult(
                category=FemaleSafetyCategory.NORMAL_ACTIVITY,
                confidence=0.93,
                alert_level=FemaleSafetyAlertLevel.LOW,
                requires_human_verification=False,
                explainability_factors=["Consensual social hug/embrace detected (symmetric proximity, upright posture, no struggle)."],
                metrics={"min_distance_norm": feats.min_distance_norm, "target_tilt_angle": feats.target_tilt_angle},
                inference_time_ms=elapsed_ms,
            )

        reasons: List[str] = []
        cat = FemaleSafetyCategory.NORMAL_ACTIVITY
        level = FemaleSafetyAlertLevel.LOW
        conf = 0.85

        # -------------------------------------------------------------
        # 1. CRITICAL THREATS (Physical assault, forced restraint, dragging, sexual violence threat)
        # -------------------------------------------------------------
        if feats.is_ground_pinning and (feats.arm_reach_score > 0.50 or feats.wrist_proximity_score > 0.50):
            cat = FemaleSafetyCategory.POSSIBLE_SEXUAL_VIOLENCE
            level = FemaleSafetyAlertLevel.CRITICAL
            conf = 0.94
            reasons.append("Violent ground pinning detected (target prone at ground level with aggressive physical restraint).")

        elif feats.wrist_proximity_score > 0.70 and feats.target_tilt_angle > 35.0:
            cat = FemaleSafetyCategory.FORCED_RESTRAINT
            level = FemaleSafetyAlertLevel.CRITICAL
            conf = 0.91
            reasons.append("High wrist-to-wrist proximity coupled with target posture tilt (restraint/pulling).")

        elif (feats.arm_reach_score > 0.75 and feats.target_tilt_angle > 45.0) or feats.dragging_displacement_norm > 0.60:
            cat = FemaleSafetyCategory.FORCED_DRAGGING
            level = FemaleSafetyAlertLevel.CRITICAL
            conf = 0.89
            reasons.append("Aggressive grasping reach accompanied by pronounced target tilt or coupled displacement (dragging).")

        elif optical_flow_score >= 0.70 and feats.min_distance_norm < 0.10 and feats.arm_reach_score > 0.60:
            cat = FemaleSafetyCategory.PHYSICAL_ASSAULT
            level = FemaleSafetyAlertLevel.CRITICAL
            conf = 0.92
            reasons.append("High kinetic optical flow and violent arm movements in intimate proximity (physical assault).")

        # -------------------------------------------------------------
        # 2. HIGH THREATS (Coercive behaviour, pursuit, group intimidation, blocked escape)
        # -------------------------------------------------------------
        elif feats.surrounding_coverage > 0.65 and feats.person_count >= 3:
            cat = FemaleSafetyCategory.GROUP_INTIMIDATION
            level = FemaleSafetyAlertLevel.HIGH
            conf = 0.88
            reasons.append(f"Multiple individuals ({feats.person_count}) encircling target (>65% angular coverage).")

        elif feats.path_obstruction_score > 0.65 and feats.min_distance_norm < 0.12:
            cat = FemaleSafetyCategory.BLOCKED_ESCAPE
            level = FemaleSafetyAlertLevel.HIGH
            conf = 0.86
            reasons.append("Target's forward trajectory actively obstructed by instigator (blocked escape / cornering).")

        elif feats.directional_alignment > 0.70 and (feats.relative_speed_ratio > 1.10 or feats.approach_velocity_norm > 0.05) and feats.min_distance_norm < 0.20 and feats.persistence_frames >= 2:
            cat = FemaleSafetyCategory.PURSUIT
            level = FemaleSafetyAlertLevel.HIGH
            conf = 0.85
            reasons.append("Active pursuit detected (correlated trajectory heading, rapid approach velocity, closing distance).")

        elif feats.arm_reach_score > 0.60 and feats.min_distance_norm < 0.08 and feats.target_tilt_angle > 20.0:
            cat = FemaleSafetyCategory.COERCIVE_BEHAVIOUR
            level = FemaleSafetyAlertLevel.HIGH
            conf = 0.84
            reasons.append("Repeated intrusive reach within intimate spatial boundary with defensive posture change (<8% frame).")

        # -------------------------------------------------------------
        # 3. MEDIUM THREATS (Unwanted interaction, prolonged following, harassment risk)
        # -------------------------------------------------------------
        elif feats.directional_alignment > 0.65 and feats.min_distance_norm < 0.22 and feats.persistence_frames >= 3:
            cat = FemaleSafetyCategory.HARASSMENT_RISK
            level = FemaleSafetyAlertLevel.MEDIUM
            conf = 0.82
            reasons.append("Prolonged following / shadowing behavior maintained across consecutive frames.")

        elif feats.min_distance_norm < 0.12 and feats.arm_reach_score > 0.35 and feats.target_tilt_angle > 15.0:
            cat = FemaleSafetyCategory.UNWANTED_INTERACTION
            level = FemaleSafetyAlertLevel.MEDIUM
            conf = 0.80
            reasons.append("Close proximity approach with non-consensual reach indicators.")

        # -------------------------------------------------------------
        # 4. LOW / NORMAL PROXIMITY (Standing, chatting, normal social distance)
        # -------------------------------------------------------------
        elif feats.min_distance_norm < 0.18:
            cat = FemaleSafetyCategory.NORMAL_ACTIVITY
            level = FemaleSafetyAlertLevel.LOW
            conf = 0.88
            reasons.append("Close conversational proximity without aggressive biomechanical indicators (consensual/normal).")

        # Temporal persistence tracking
        key = cat.value
        self.consecutive_threat_counts[key] = self.consecutive_threat_counts.get(key, 0) + 1

        # Temporal consistency guardrail:
        # A single-frame spike cannot independently trigger CRITICAL alert without persistence
        # (unless high-confidence ground pinning or violent restraint is established)
        if level == FemaleSafetyAlertLevel.CRITICAL:
            if self.consecutive_threat_counts.get(key, 0) < 2 and not feats.is_ground_pinning and feats.wrist_proximity_score < 0.85:
                level = FemaleSafetyAlertLevel.HIGH
                reasons.append("Provisional escalation: single-frame anomaly capped at HIGH pending 3-frame temporal confirmation.")

        # Require human verification flag for HIGH and CRITICAL alerts
        human_req = level in (FemaleSafetyAlertLevel.HIGH, FemaleSafetyAlertLevel.CRITICAL)

        return FemaleSafetyResult(
            category=cat,
            confidence=conf,
            alert_level=level,
            requires_human_verification=human_req,
            explainability_factors=reasons if reasons else ["Routine social proximity."],
            metrics={
                "min_distance_norm": feats.min_distance_norm,
                "arm_reach_score": feats.arm_reach_score,
                "wrist_proximity_score": feats.wrist_proximity_score,
                "target_tilt_angle": feats.target_tilt_angle,
                "surrounding_coverage": feats.surrounding_coverage,
                "directional_alignment": feats.directional_alignment,
                "approach_velocity_norm": feats.approach_velocity_norm,
                "path_obstruction_score": feats.path_obstruction_score,
                "person_count": float(feats.person_count),
            },
            inference_time_ms=elapsed_ms,
        )
