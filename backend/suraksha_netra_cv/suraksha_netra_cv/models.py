"""
Unified data models and visualization contracts for Suraksha Netra CV.
Provides structured contracts for detections, tracks, pose keypoints,
movement features, frame-level inference results, and OpenCV annotation helpers.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Tuple, Union
import numpy as np

# 17 COCO Keypoint names
COCO_KEYPOINTS = [
    "nose",           # 0
    "left_eye",       # 1
    "right_eye",      # 2
    "left_ear",       # 3
    "right_ear",      # 4
    "left_shoulder",  # 5
    "right_shoulder", # 6
    "left_elbow",     # 7
    "right_elbow",    # 8
    "left_wrist",     # 9
    "right_wrist",    # 10
    "left_hip",       # 11
    "right_hip",      # 12
    "left_knee",      # 13
    "right_knee",     # 14
    "left_ankle",     # 15
    "right_ankle",    # 16
]

# Standard COCO Skeleton connection pairs (index_a, index_b)
SKELETON_PAIRS: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),        # Facial connections
    (5, 6),                                # Shoulders
    (5, 7), (7, 9),                        # Left arm
    (6, 8), (8, 10),                       # Right arm
    (5, 11), (6, 12),                      # Torso sides
    (11, 12),                              # Hips
    (11, 13), (13, 15),                    # Left leg
    (12, 14), (14, 16),                    # Right leg
]


@dataclass
class Keypoint:
    """Single 2D pose keypoint with confidence."""
    x: float
    y: float
    confidence: float
    name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Keypoint:
        return cls(
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            confidence=float(data.get("confidence", 0.0)),
            name=data.get("name"),
        )


@dataclass
class PoseKeypoints:
    """17 COCO pose keypoints and biomechanical posture analysis."""
    keypoints: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, conf)
    tilt_angle: float = 0.0          # Degrees from vertical (0=standing upright, 90=prone)
    aspect_ratio: float = 0.0        # Width / Height of pose bounds
    posture: str = "standing"        # standing, sitting, crouching, prone, fallen, unknown
    fall_indicator: float = 0.0      # Score in [0.0, 1.0] indicating fall likelihood
    is_fall: bool = False            # Boolean flag triggered when fall_indicator exceeds threshold
    method: str = "yolo_pose"        # yolo_pose or bbox_heuristic

    def to_dict(self) -> Dict[str, Any]:
        return {
            "keypoints": [list(kp) for kp in self.keypoints],
            "tilt_angle": round(float(self.tilt_angle), 2),
            "aspect_ratio": round(float(self.aspect_ratio), 3),
            "posture": str(self.posture),
            "fall_indicator": round(float(self.fall_indicator), 3),
            "is_fall": bool(self.is_fall),
            "method": str(self.method),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PoseKeypoints:
        raw_kps = data.get("keypoints", [])
        formatted_kps = [
            (float(pt[0]), float(pt[1]), float(pt[2]) if len(pt) > 2 else 1.0)
            for pt in raw_kps
        ]
        return cls(
            keypoints=formatted_kps,
            tilt_angle=float(data.get("tilt_angle", 0.0)),
            aspect_ratio=float(data.get("aspect_ratio", 0.0)),
            posture=str(data.get("posture", "standing")),
            fall_indicator=float(data.get("fall_indicator", 0.0)),
            is_fall=bool(data.get("is_fall", False)),
            method=str(data.get("method", "yolo_pose")),
        )


@dataclass
class MovementFeatures:
    """Track-level kinematics and motion dynamics."""
    velocity: float = 0.0               # Pixels per frame
    vx: float = 0.0                     # Horizontal velocity component
    vy: float = 0.0                     # Vertical velocity component
    acceleration: float = 0.0           # Velocity change rate (pixels / frame^2)
    heading: float = 0.0                # Direction of movement in degrees [0, 360)
    trajectory_change: float = 0.0      # Turn angle delta in degrees
    loiter_duration_seconds: float = 0.0
    is_running: bool = False
    is_abrupt_movement: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "velocity": round(float(self.velocity), 2),
            "vx": round(float(self.vx), 2),
            "vy": round(float(self.vy), 2),
            "acceleration": round(float(self.acceleration), 2),
            "heading": round(float(self.heading), 1),
            "trajectory_change": round(float(self.trajectory_change), 1),
            "loiter_duration_seconds": round(float(self.loiter_duration_seconds), 1),
            "is_running": bool(self.is_running),
            "is_abrupt_movement": bool(self.is_abrupt_movement),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MovementFeatures:
        return cls(
            velocity=float(data.get("velocity", 0.0)),
            vx=float(data.get("vx", 0.0)),
            vy=float(data.get("vy", 0.0)),
            acceleration=float(data.get("acceleration", 0.0)),
            heading=float(data.get("heading", 0.0)),
            trajectory_change=float(data.get("trajectory_change", 0.0)),
            loiter_duration_seconds=float(data.get("loiter_duration_seconds", 0.0)),
            is_running=bool(data.get("is_running", False)),
            is_abrupt_movement=bool(data.get("is_abrupt_movement", False)),
        )


@dataclass
class PersonTrack:
    """
    Unified detection and persistent track data contract.
    Maintains compatibility with legacy Detection objects while supporting
    normalized bounding boxes, rich pose data, and kinematic movement features.
    """
    class_name: str = "person"
    confidence: float = 0.0
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x1, y1, x2, y2 absolute pixels
    bbox_normalized: Optional[Tuple[float, float, float, float]] = None  # nx1, ny1, nx2, ny2 in [0, 1]
    track_id: Optional[int] = None
    pose: Optional[Union[Dict[str, Any], PoseKeypoints]] = None
    movement: Optional[Union[Dict[str, Any], MovementFeatures]] = None
    state: str = "tracked"  # new, tracked, lost, removed
    age: int = 1
    disappeared: int = 0

    def compute_normalized_bbox(self, frame_w: int, frame_h: int) -> Tuple[float, float, float, float]:
        """Compute and set normalized bounding box coordinates in [0.0, 1.0]."""
        if frame_w <= 0 or frame_h <= 0:
            self.bbox_normalized = (0.0, 0.0, 0.0, 0.0)
            return self.bbox_normalized
        x1, y1, x2, y2 = self.bbox
        nx1 = max(0.0, min(1.0, float(x1) / frame_w))
        ny1 = max(0.0, min(1.0, float(y1) / frame_h))
        nx2 = max(0.0, min(1.0, float(x2) / frame_w))
        ny2 = max(0.0, min(1.0, float(y2) / frame_h))
        self.bbox_normalized = (nx1, ny1, nx2, ny2)
        return self.bbox_normalized

    @property
    def centroid(self) -> Tuple[float, float]:
        """Centroid (cx, cy) of bounding box in pixel coordinates."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    def to_dict(self) -> Dict[str, Any]:
        pose_dict = None
        if isinstance(self.pose, PoseKeypoints):
            pose_dict = self.pose.to_dict()
        elif isinstance(self.pose, dict):
            pose_dict = self.pose

        movement_dict = None
        if isinstance(self.movement, MovementFeatures):
            movement_dict = self.movement.to_dict()
        elif isinstance(self.movement, dict):
            movement_dict = self.movement

        res: Dict[str, Any] = {
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "track_id": self.track_id,
            "state": self.state,
            "age": self.age,
            "disappeared": self.disappeared,
        }
        if self.bbox_normalized is not None:
            res["bbox_normalized"] = [round(float(v), 4) for v in self.bbox_normalized]
        if pose_dict is not None:
            res["pose"] = pose_dict
        if movement_dict is not None:
            res["movement"] = movement_dict
        return res

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PersonTrack:
        bbox_raw = data.get("bbox", (0.0, 0.0, 0.0, 0.0))
        bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))

        bbox_norm_raw = data.get("bbox_normalized")
        bbox_norm = None
        if bbox_norm_raw is not None and len(bbox_norm_raw) == 4:
            bbox_norm = (
                float(bbox_norm_raw[0]),
                float(bbox_norm_raw[1]),
                float(bbox_norm_raw[2]),
                float(bbox_norm_raw[3]),
            )

        pose_data = data.get("pose")
        pose = PoseKeypoints.from_dict(pose_data) if isinstance(pose_data, dict) else pose_data

        movement_data = data.get("movement")
        movement = MovementFeatures.from_dict(movement_data) if isinstance(movement_data, dict) else movement_data

        return cls(
            class_name=str(data.get("class_name", "person")),
            confidence=float(data.get("confidence", 0.0)),
            bbox=bbox,
            bbox_normalized=bbox_norm,
            track_id=data.get("track_id"),
            pose=pose,
            movement=movement,
            state=str(data.get("state", "tracked")),
            age=int(data.get("age", 1)),
            disappeared=int(data.get("disappeared", 0)),
        )


@dataclass
class FrameInferenceResult:
    """
    Comprehensive inference result for a single processed video frame.
    Integrates person detections, ByteTrack IDs, pose posture classification,
    VideoMAE / motion action recognition, and crowd behaviour analysis.
    """
    camera_id: str
    timestamp: str
    detections: List[PersonTrack] = field(default_factory=list)
    person_count: int = 0
    processing_time_ms: float = 0.0
    frame_shape: Optional[Tuple[int, int]] = None  # (height, width)
    fall_alert: bool = False
    violence_probability: float = 0.0
    action_label: str = "normal"
    action_confidence: float = 0.0
    crowd_density: float = 0.0
    crowd_dispersion_rate: float = 0.0
    abnormal_activity_score: float = 0.0
    abnormal_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "detections": [d.to_dict() for d in self.detections],
            "person_count": int(self.person_count),
            "processing_time_ms": round(float(self.processing_time_ms), 2),
            "frame_shape": list(self.frame_shape) if self.frame_shape else None,
            "fall_alert": bool(self.fall_alert),
            "violence_probability": round(float(self.violence_probability), 4),
            "action_label": str(self.action_label),
            "action_confidence": round(float(self.action_confidence), 4),
            "crowd_density": round(float(self.crowd_density), 4),
            "crowd_dispersion_rate": round(float(self.crowd_dispersion_rate), 4),
            "abnormal_activity_score": round(float(self.abnormal_activity_score), 4),
            "abnormal_reasons": list(self.abnormal_reasons),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FrameInferenceResult:
        dets = [PersonTrack.from_dict(d) for d in data.get("detections", [])]
        raw_shape = data.get("frame_shape")
        shape = (int(raw_shape[0]), int(raw_shape[1])) if raw_shape and len(raw_shape) >= 2 else None
        return cls(
            camera_id=str(data.get("camera_id", "cam")),
            timestamp=str(data.get("timestamp", "")),
            detections=dets,
            person_count=int(data.get("person_count", len(dets))),
            processing_time_ms=float(data.get("processing_time_ms", 0.0)),
            frame_shape=shape,
            fall_alert=bool(data.get("fall_alert", False)),
            violence_probability=float(data.get("violence_probability", 0.0)),
            action_label=str(data.get("action_label", "normal")),
            action_confidence=float(data.get("action_confidence", 0.0)),
            crowd_density=float(data.get("crowd_density", 0.0)),
            crowd_dispersion_rate=float(data.get("crowd_dispersion_rate", 0.0)),
            abnormal_activity_score=float(data.get("abnormal_activity_score", 0.0)),
            abnormal_reasons=list(data.get("abnormal_reasons", [])),
        )


def annotate_frame(
    frame: np.ndarray,
    result: Union[FrameInferenceResult, Any],
    draw_boxes: bool = True,
    draw_ids: bool = True,
    draw_poses: bool = True,
    draw_movement: bool = True,
    draw_badges: bool = True,
) -> np.ndarray:
    """
    Annotate video frame with OpenCV drawing bounding boxes, ByteTrack IDs,
    17-keypoint pose skeletons, kinematics badges, and status banner.

    Args:
        frame: OpenCV image array (H, W, 3) in BGR format.
        result: FrameInferenceResult or compatible object with detections.
        draw_boxes: Whether to draw bounding boxes.
        draw_ids: Whether to draw track IDs and confidence labels.
        draw_poses: Whether to render pose skeletons.
        draw_movement: Whether to draw velocity vectors/badges.
        draw_badges: Whether to render the top safety banner.

    Returns:
        Annotated copy of the frame.
    """
    import cv2

    annotated = frame.copy()
    h, w = annotated.shape[:2]

    # Normalize result object to access detections
    detections = getattr(result, "detections", [])
    if isinstance(detections, list) and len(detections) > 0 and isinstance(detections[0], dict):
        detections = [PersonTrack.from_dict(d) for d in detections]

    fall_alert = getattr(result, "fall_alert", False)
    violence_prob = getattr(result, "violence_probability", 0.0)
    abnormal_score = getattr(result, "abnormal_activity_score", 0.0)
    action_label = getattr(result, "action_label", "normal")
    camera_id = getattr(result, "camera_id", "cam")
    person_count = getattr(result, "person_count", len(detections))

    # Base colors (BGR)
    COLOR_NORMAL = (0, 200, 0)      # Green
    COLOR_ALERT = (0, 0, 220)       # Red
    COLOR_WARNING = (0, 165, 255)   # Amber / Orange
    COLOR_POSE = (255, 128, 0)      # Light Blue (BGR)
    COLOR_JOINTS = (0, 255, 255)    # Yellow

    for det in detections:
        # Extract bbox
        bbox = getattr(det, "bbox", (0, 0, 0, 0))
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        # Check track ID and attributes
        track_id = getattr(det, "track_id", None)
        conf = getattr(det, "confidence", 0.0)
        pose = getattr(det, "pose", None)
        movement = getattr(det, "movement", None)

        # Determine individual status color
        det_color = COLOR_NORMAL
        is_fall = False
        if pose:
            if isinstance(pose, PoseKeypoints):
                is_fall = pose.is_fall or pose.posture in ("fallen", "prone")
            elif isinstance(pose, dict):
                is_fall = pose.get("is_fall", False) or pose.get("posture") in ("fallen", "prone")

        is_running = False
        if movement:
            if isinstance(movement, MovementFeatures):
                is_running = movement.is_running
            elif isinstance(movement, dict):
                is_running = movement.get("is_running", False)

        if is_fall:
            det_color = COLOR_ALERT
        elif is_running:
            det_color = COLOR_WARNING

        # 1. Draw Bounding Box
        if draw_boxes and x2 > x1 and y2 > y1:
            thickness = 2 if not is_fall else 3
            cv2.rectangle(annotated, (x1, y1), (x2, y2), det_color, thickness)

            # Label badge
            if draw_ids:
                label_parts = ["Person"]
                if track_id is not None:
                    label_parts.append(f"#{track_id}")
                label_parts.append(f"{conf:.2f}")
                if is_fall:
                    label_parts.append("FALL")
                elif is_running:
                    label_parts.append("RUN")

                label = " | ".join(label_parts)
                (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                badge_y1 = max(0, y1 - lh - 6)
                badge_y2 = y1
                cv2.rectangle(annotated, (x1, badge_y1), (x1 + lw + 6, badge_y2), det_color, -1)
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 3, badge_y2 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # 2. Draw Movement vector
        if draw_movement and movement is not None and x2 > x1 and y2 > y1:
            vx = getattr(movement, "vx", 0.0) if not isinstance(movement, dict) else movement.get("vx", 0.0)
            vy = getattr(movement, "vy", 0.0) if not isinstance(movement, dict) else movement.get("vy", 0.0)
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            if abs(vx) > 0.5 or abs(vy) > 0.5:
                end_x = int(cx + vx * 3.0)
                end_y = int(cy + vy * 3.0)
                cv2.arrowedLine(annotated, (cx, cy), (end_x, end_y), (0, 255, 255), 2, tipLength=0.3)

        # 3. Draw Pose Skeletons (17 COCO keypoints)
        if draw_poses and pose:
            kps = None
            if isinstance(pose, PoseKeypoints):
                kps = pose.keypoints
            elif isinstance(pose, dict):
                kps = pose.get("keypoints", [])

            if kps and len(kps) == 17:
                # Draw skeleton links
                for p1, p2 in SKELETON_PAIRS:
                    pt1, pt2 = kps[p1], kps[p2]
                    conf1 = pt1[2] if len(pt1) > 2 else 1.0
                    conf2 = pt2[2] if len(pt2) > 2 else 1.0
                    if conf1 > 0.3 and conf2 > 0.3:
                        x_a, y_a = int(pt1[0]), int(pt1[1])
                        x_b, y_b = int(pt2[0]), int(pt2[1])
                        if 0 <= x_a < w and 0 <= y_a < h and 0 <= x_b < w and 0 <= y_b < h:
                            cv2.line(annotated, (x_a, y_a), (x_b, y_b), COLOR_POSE, 2, cv2.LINE_AA)

                # Draw joint points
                for kp in kps:
                    kx, ky = int(kp[0]), int(kp[1])
                    kconf = kp[2] if len(kp) > 2 else 1.0
                    if kconf > 0.3 and 0 <= kx < w and 0 <= ky < h:
                        cv2.circle(annotated, (kx, ky), 3, COLOR_JOINTS, -1, cv2.LINE_AA)

    # 4. Top Status Banner Badge
    if draw_badges:
        banner_height = 36
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)

        # Build status indicator
        status_text = "STATUS: NORMAL"
        status_color = (0, 255, 0)  # Green
        if fall_alert:
            status_text = "ALERT: FALL DETECTED"
            status_color = (0, 0, 255)  # Red
        elif violence_prob > 0.5:
            status_text = f"ALERT: VIOLENCE DETECTED ({violence_prob:.0%})"
            status_color = (0, 0, 255)
        elif abnormal_score > 0.6:
            status_text = f"WARNING: ABNORMAL BEHAVIOUR ({abnormal_score:.2f})"
            status_color = (0, 165, 255)

        banner_info = (
            f"SURAKSHA NETRA | {camera_id.upper()} | People: {person_count} | "
            f"Action: {action_label} | {status_text}"
        )
        cv2.putText(
            annotated,
            banner_info,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            2,
            cv2.LINE_AA,
        )

    return annotated
