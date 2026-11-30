"""
Human Pose Estimation and Biomechanical Posture Analysis for Suraksha Netra CV.
Supports YOLO pose estimation (YOLO26, YOLO11, YOLO8) with graceful fallback,
17 COCO keypoint extraction, body tilt calculation, posture classification,
and continuous fall indicator scoring.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Union
import numpy as np

from .models import PoseKeypoints, COCO_KEYPOINTS, PersonTrack

logger = logging.getLogger(__name__)


def compute_body_tilt_angle(
    keypoints: List[Tuple[float, float, float]],
    bbox: Optional[Tuple[float, float, float, float]] = None,
) -> float:
    """
    Compute body tilt angle in degrees relative to vertical axis (0 deg = upright, 90 deg = horizontal).

    Uses the vector from the hip midpoint (keypoints 11, 12) to the shoulder midpoint (keypoints 5, 6).
    Falls back to nose-to-ankle or bounding box orientation if keypoints are missing/low confidence.
    """
    if keypoints and len(keypoints) >= 17:
        k5, k6 = keypoints[5], keypoints[6]    # Shoulders
        k11, k12 = keypoints[11], keypoints[12]  # Hips

        # Check shoulder and hip confidence
        conf_shoulder = (k5[2] + k6[2]) / 2.0
        conf_hip = (k11[2] + k12[2]) / 2.0

        if conf_shoulder > 0.25 and conf_hip > 0.25:
            shoulder_mid = ((k5[0] + k6[0]) / 2.0, (k5[1] + k6[1]) / 2.0)
            hip_mid = ((k11[0] + k12[0]) / 2.0, (k11[1] + k12[1]) / 2.0)

            # In image coords, y increases downward.
            # Upright standing: hip_mid[1] > shoulder_mid[1], so dx ~ 0, dy < 0
            dx = shoulder_mid[0] - hip_mid[0]
            dy = shoulder_mid[1] - hip_mid[1]

            angle_rad = math.atan2(abs(dx), abs(dy) + 1e-6)
            return float(math.degrees(angle_rad))

        # Fallback to nose (0) to ankle midpoint (15, 16)
        k0 = keypoints[0]
        k15, k16 = keypoints[15], keypoints[16]
        if k0[2] > 0.25 and (k15[2] > 0.25 or k16[2] > 0.25):
            ankle_x = (k15[0] + k16[0]) / 2.0
            ankle_y = (k15[1] + k16[1]) / 2.0
            dx = k0[0] - ankle_x
            dy = k0[1] - ankle_y
            return float(math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6)))

    # Fallback to bounding box aspect ratio
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        if w > h:
            # Horizontal bbox suggests strong tilt
            angle = min(90.0, float(math.degrees(math.atan2(w, h))))
            return angle
        else:
            angle = float(math.degrees(math.atan2(w / 3.0, h)))
            return min(45.0, angle)

    return 0.0


def compute_aspect_ratio(
    bbox: Tuple[float, float, float, float],
    keypoints: Optional[List[Tuple[float, float, float]]] = None,
) -> float:
    """Compute width / height aspect ratio."""
    x1, y1, x2, y2 = bbox
    w = max(1e-3, float(x2 - x1))
    h = max(1e-3, float(y2 - y1))
    return float(w / h)


def classify_posture(
    keypoints: List[Tuple[float, float, float]],
    bbox: Tuple[float, float, float, float],
    tilt_angle: float,
) -> str:
    """
    Classify human posture: 'standing', 'sitting', 'crouching', 'prone', or 'fallen'.
    """
    aspect = compute_aspect_ratio(bbox, keypoints)

    # 1. Prone / Fallen checks
    if tilt_angle >= 60.0 or aspect >= 1.35:
        # Check if head is low to ground
        if keypoints and len(keypoints) >= 17:
            k0 = keypoints[0]   # nose
            k11 = keypoints[11] # left hip
            k12 = keypoints[12] # right hip
            hip_y = (k11[1] + k12[1]) / 2.0
            # If head is below or at hip level, high certainty of fallen
            if k0[2] > 0.2 and k0[1] >= hip_y - 20:
                return "fallen"
        return "prone"

    # 2. Sitting vs Crouching vs Standing checks using keypoint biomechanics
    if keypoints and len(keypoints) >= 17:
        k11, k12 = keypoints[11], keypoints[12]  # Hips
        k13, k14 = keypoints[13], keypoints[14]  # Knees
        k15, k16 = keypoints[15], keypoints[16]  # Ankles

        conf_legs = (k11[2] + k12[2] + k13[2] + k14[2] + k15[2] + k16[2]) / 6.0
        if conf_legs > 0.25:
            hip_y = (k11[1] + k12[1]) / 2.0
            knee_y = (k13[1] + k14[1]) / 2.0
            ankle_y = (k15[1] + k16[1]) / 2.0

            thigh_drop = knee_y - hip_y
            shin_drop = ankle_y - knee_y
            total_leg_drop = ankle_y - hip_y

            # Sitting: thigh is horizontal, knees are at similar height to hips
            if thigh_drop < 0.25 * total_leg_drop and tilt_angle < 50.0:
                return "sitting"

            # Crouching: hips are very close to ankles
            if total_leg_drop < 0.3 * (bbox[3] - bbox[1]) and tilt_angle < 50.0:
                return "crouching"

    # 3. Bounding box heuristic fallback
    if aspect > 0.85:
        return "sitting"

    return "standing"


def calculate_fall_indicator(
    keypoints: List[Tuple[float, float, float]],
    bbox: Tuple[float, float, float, float],
    tilt_angle: float,
) -> Tuple[float, bool]:
    """
    Calculate fall indicator score in [0.0, 1.0] and boolean fall flag.

    Weights:
    - Torso tilt angle (0 to 90 deg) -> weight 0.40
    - Aspect ratio (w / h)           -> weight 0.30
    - Head height inversion          -> weight 0.20
    - Bounding box height drop       -> weight 0.10
    """
    # Score 1: Tilt score (0 at 0 deg, 1.0 at >= 75 deg)
    s_tilt = min(1.0, max(0.0, tilt_angle / 75.0))

    # Score 2: Aspect ratio score (0 at <= 0.6, 1.0 at >= 1.4)
    aspect = compute_aspect_ratio(bbox)
    s_aspect = min(1.0, max(0.0, (aspect - 0.6) / 0.8))

    # Score 3: Head inversion / low height
    s_head = 0.0
    if keypoints and len(keypoints) >= 17:
        k0 = keypoints[0]
        k11, k12 = keypoints[11], keypoints[12]
        if k0[2] > 0.25 and (k11[2] > 0.25 or k12[2] > 0.25):
            hip_y = (k11[1] + k12[1]) / 2.0
            # If head is at or below hips
            if k0[1] >= hip_y:
                s_head = 1.0
            elif k0[1] >= hip_y - (bbox[3] - bbox[1]) * 0.25:
                s_head = 0.5

    # Score 4: Absolute height check (fallen people have small vertical pixel extent)
    h_px = max(1.0, bbox[3] - bbox[1])
    s_height = 1.0 if (h_px < 180 and aspect > 1.1) else 0.0

    fall_score = 0.40 * s_tilt + 0.30 * s_aspect + 0.20 * s_head + 0.10 * s_height
    fall_score = float(min(1.0, max(0.0, fall_score)))

    is_fall = fall_score >= 0.60
    return fall_score, is_fall


def estimate_pose_from_bbox(
    bbox: Tuple[float, float, float, float]
) -> PoseKeypoints:
    """
    Heuristic pose keypoint approximation when pose model weights are not loaded.
    Generates synthetic 17-keypoint skeleton based on anthropometric proportions.
    """
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0

    # 17 COCO keypoints approximate positions
    if w > 1.35 * h:
        # Horizontal / prone posture: spine aligned horizontally
        cy = (y1 + y2) / 2.0
        kps: List[Tuple[float, float, float]] = [
            (x1 + 0.10 * w, cy, 0.5),                    # 0: nose
            (x1 + 0.08 * w, cy - 0.05 * h, 0.5),         # 1: left eye
            (x1 + 0.08 * w, cy + 0.05 * h, 0.5),         # 2: right eye
            (x1 + 0.09 * w, cy - 0.10 * h, 0.5),         # 3: left ear
            (x1 + 0.09 * w, cy + 0.10 * h, 0.5),         # 4: right ear
            (x1 + 0.22 * w, cy - 0.25 * h, 0.6),         # 5: left shoulder
            (x1 + 0.22 * w, cy + 0.25 * h, 0.6),         # 6: right shoulder
            (x1 + 0.38 * w, cy - 0.30 * h, 0.5),         # 7: left elbow
            (x1 + 0.38 * w, cy + 0.30 * h, 0.5),         # 8: right elbow
            (x1 + 0.52 * w, cy - 0.32 * h, 0.5),         # 9: left wrist
            (x1 + 0.52 * w, cy + 0.32 * h, 0.5),         # 10: right wrist
            (x1 + 0.55 * w, cy - 0.15 * h, 0.6),         # 11: left hip
            (x1 + 0.55 * w, cy + 0.15 * h, 0.6),         # 12: right hip
            (x1 + 0.75 * w, cy - 0.18 * h, 0.6),         # 13: left knee
            (x1 + 0.75 * w, cy + 0.18 * h, 0.6),         # 14: right knee
            (x1 + 0.95 * w, cy - 0.20 * h, 0.6),         # 15: left ankle
            (x1 + 0.95 * w, cy + 0.20 * h, 0.6),         # 16: right ankle
        ]
    else:
        # Standard vertical / standing posture
        kps: List[Tuple[float, float, float]] = [
            (cx, y1 + 0.10 * h, 0.5),                    # 0: nose
            (cx - 0.05 * w, y1 + 0.08 * h, 0.5),         # 1: left eye
            (cx + 0.05 * w, y1 + 0.08 * h, 0.5),         # 2: right eye
            (cx - 0.10 * w, y1 + 0.09 * h, 0.5),         # 3: left ear
            (cx + 0.10 * w, y1 + 0.09 * h, 0.5),         # 4: right ear
            (cx - 0.25 * w, y1 + 0.22 * h, 0.6),         # 5: left shoulder
            (cx + 0.25 * w, y1 + 0.22 * h, 0.6),         # 6: right shoulder
            (cx - 0.30 * w, y1 + 0.38 * h, 0.5),         # 7: left elbow
            (cx + 0.30 * w, y1 + 0.38 * h, 0.5),         # 8: right elbow
            (cx - 0.32 * w, y1 + 0.52 * h, 0.5),         # 9: left wrist
            (cx + 0.32 * w, y1 + 0.52 * h, 0.5),         # 10: right wrist
            (cx - 0.15 * w, y1 + 0.55 * h, 0.6),         # 11: left hip
            (cx + 0.15 * w, y1 + 0.55 * h, 0.6),         # 12: right hip
            (cx - 0.18 * w, y1 + 0.75 * h, 0.6),         # 13: left knee
            (cx + 0.18 * w, y1 + 0.75 * h, 0.6),         # 14: right knee
            (cx - 0.20 * w, y1 + 0.95 * h, 0.6),         # 15: left ankle
            (cx + 0.20 * w, y1 + 0.95 * h, 0.6),         # 16: right ankle
        ]

    tilt = compute_body_tilt_angle(kps, bbox)
    aspect = compute_aspect_ratio(bbox, kps)
    posture = classify_posture(kps, bbox, tilt)
    fall_score, is_fall = calculate_fall_indicator(kps, bbox, tilt)

    return PoseKeypoints(
        keypoints=kps,
        tilt_angle=tilt,
        aspect_ratio=aspect,
        posture=posture,
        fall_indicator=fall_score,
        is_fall=is_fall,
        method="bbox_heuristic",
    )


class PoseEstimator:
    """
    Human Pose Estimator supporting YOLOv8, YOLO11, and YOLO26 pose architectures
    with automated model resolution, keypoint extraction, and biomechanical posture analysis.
    """

    SUPPORTED_PREFIXES = ("yolov8", "yolo11", "yolo26")

    def __init__(
        self,
        model_name: str = "yolov8n-pose",
        model_path: Optional[str] = None,
        device: str = "cpu",
        use_gpu: bool = False,
        confidence_threshold: float = 0.5,
        fallback_on_missing: bool = True,
        **kwargs,
    ):
        if model_path is not None:
            model_name = model_path
        if use_gpu:
            device = "cuda"
        self.model_name = self._resolve_model_name(model_name)
        self.device = device
        self.use_gpu = use_gpu or (device == "cuda")
        self.confidence_threshold = confidence_threshold
        self.fallback_on_missing = fallback_on_missing

        self.model = None
        self.is_loaded = False
        self._load_model()

    @classmethod
    def _resolve_model_name(cls, name: str) -> str:
        """Ensure model filename format is standard (e.g. yolo11n-pose.pt)."""
        clean = name.strip()
        if not (clean.endswith(".pt") or clean.endswith(".onnx") or clean.endswith(".engine")):
            clean = f"{clean}.pt"
        return clean

    def _load_model(self):
        """Attempt to load YOLO pose model via Ultralytics."""
        try:
            from ultralytics import YOLO
            target_path = self.model_name
            candidate_paths = [
                Path(self.model_name),
                Path("backend") / self.model_name,
                Path(__file__).resolve().parent / self.model_name,
                Path(__file__).resolve().parent.parent / self.model_name,
                Path(__file__).resolve().parent.parent.parent / self.model_name,
                Path(__file__).resolve().parent.parent.parent / "backend" / self.model_name,
                Path(__file__).resolve().parent.parent.parent.parent / self.model_name,
                Path(__file__).resolve().parent.parent.parent.parent / "backend" / self.model_name,
            ]
            for p in candidate_paths:
                if p.is_file():
                    target_path = str(p)
                    break
            self.model = YOLO(target_path)
            self.model.to(self.device)
            self.is_loaded = True
            logger.info(f"Loaded YOLO Pose model {target_path} on {self.device}")
        except Exception as e:
            self.is_loaded = False
            self.model = None
            if self.fallback_on_missing:
                logger.warning(
                    f"Pose model '{self.model_name}' could not be loaded ({e}). "
                    f"Operating in heuristic fallback posture mode."
                )
            else:
                raise RuntimeError(f"Failed to load pose model {self.model_name}: {e}") from e

    def get_status(self) -> Dict[str, str]:
        """Expose whether pose model is loaded or running in fallback."""
        if self.is_loaded and self.model is not None:
            return {
                "model": str(self.model_name),
                "status": "loaded",
                "inference_mode": "yolo_pose",
                "pose_source": "yolo_pose",
            }
        return {
            "model": str(self.model_name),
            "status": "unavailable",
            "fallback": "bbox_heuristic_posture",
            "pose_source": "bbox_heuristic",
        }

    def estimate(
        self,
        frame: np.ndarray,
        detections: Optional[List[Any]] = None,
    ) -> List[PoseKeypoints]:
        """
        Estimate pose keypoints for people in the frame.

        Args:
            frame: Input image array (H, W, 3).
            detections: Optional list of person bounding boxes / PersonTrack / Detection.

        Returns:
            List of PoseKeypoints corresponding to detections or frame instances.
        """
        h, w = frame.shape[:2]

        if not self.is_loaded or self.model is None:
            # Fallback estimation using bounding boxes
            results = []
            if detections:
                for det in detections:
                    bbox = getattr(det, "bbox", None)
                    if bbox is None and isinstance(det, dict):
                        bbox = det.get("bbox", (0, 0, w, h))
                    if bbox is None:
                        bbox = (0, 0, w, h)
                    pk = estimate_pose_from_bbox(bbox)
                    results.append(pk)
            return results

        # Run model inference
        try:
            pose_outputs = self.model(
                frame,
                conf=self.confidence_threshold,
                verbose=False,
            )
            res = pose_outputs[0]

            pose_results: List[PoseKeypoints] = []
            if res.keypoints is not None and len(res.keypoints) > 0:
                xy_data = res.keypoints.xy.cpu().numpy()
                conf_data = (
                    res.keypoints.conf.cpu().numpy()
                    if res.keypoints.conf is not None
                    else np.ones((len(xy_data), 17), dtype=np.float32)
                )

                for i in range(len(xy_data)):
                    pts = []
                    for k in range(17):
                        if k < len(xy_data[i]):
                            px, py = float(xy_data[i][k][0]), float(xy_data[i][k][1])
                            pconf = float(conf_data[i][k]) if k < len(conf_data[i]) else 1.0
                            pts.append((px, py, pconf))
                        else:
                            pts.append((0.0, 0.0, 0.0))

                    # Associate with bbox if boxes available
                    bbox = None
                    if res.boxes is not None and i < len(res.boxes):
                        bx = res.boxes.xyxy[i].tolist()
                        bbox = (bx[0], bx[1], bx[2], bx[3])
                    elif detections and i < len(detections):
                        bbox = getattr(detections[i], "bbox", (0, 0, w, h))
                    else:
                        bbox = (0, 0, w, h)

                    tilt = compute_body_tilt_angle(pts, bbox)
                    aspect = compute_aspect_ratio(bbox, pts)
                    posture = classify_posture(pts, bbox, tilt)
                    fall_score, is_fall = calculate_fall_indicator(pts, bbox, tilt)

                    pk = PoseKeypoints(
                        keypoints=pts,
                        tilt_angle=tilt,
                        aspect_ratio=aspect,
                        posture=posture,
                        fall_indicator=fall_score,
                        is_fall=is_fall,
                        method="yolo_pose",
                    )
                    pose_results.append(pk)

            if not pose_results and detections:
                for det in detections:
                    bbox = getattr(det, "bbox", None)
                    if bbox is None and isinstance(det, dict):
                        bbox = det.get("bbox", (0, 0, w, h))
                    if bbox is not None:
                        pose_results.append(estimate_pose_from_bbox(bbox))

            return pose_results

        except Exception as e:
            logger.warning(f"Inference error in PoseEstimator: {e}")
            if self.fallback_on_missing and detections:
                return [
                    estimate_pose_from_bbox(getattr(d, "bbox", (0, 0, w, h)))
                    for d in detections
                ]
            raise
