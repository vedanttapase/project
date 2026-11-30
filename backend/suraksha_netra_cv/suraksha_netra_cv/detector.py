"""
Person detection with persistent tracking, pose estimation, action recognition,
and behavioural feature extraction.
Supports YOLO26, YOLO11, and YOLOv8 models dynamically with graceful fallback.
"""

from __future__ import annotations

import os
import time
import logging
from typing import List, Optional, Dict, Any, Tuple, Union
from dataclasses import dataclass, asdict, field
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from .models import (
    PersonTrack,
    PoseKeypoints,
    MovementFeatures,
    FrameInferenceResult,
    annotate_frame,
)
from .bytetrack import ByteTracker, STrack
from .pose import PoseEstimator, estimate_pose_from_bbox
from .videomae import ActionRecognizer, ActionRecognitionResult
from .behavior import BehaviorExtractor

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """
    Single person detection with absolute and normalized coordinates,
    track ID, pose estimation, and movement features.
    """
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 absolute pixel coordinates
    class_id: int = 0
    bbox_normalized: Optional[Tuple[float, float, float, float]] = None  # nx1, ny1, nx2, ny2 in [0, 1]
    track_id: Optional[int] = None
    pose: Optional[Union[Dict[str, Any], PoseKeypoints]] = None
    movement: Optional[Union[Dict[str, Any], MovementFeatures]] = None

    def compute_normalized_bbox(self, frame_w: int, frame_h: int) -> Tuple[float, float, float, float]:
        """Compute and store normalized coordinates in range [0.0, 1.0]."""
        if frame_w <= 0 or frame_h <= 0:
            self.bbox_normalized = (0.0, 0.0, 0.0, 0.0)
            return self.bbox_normalized
        x1, y1, x2, y2 = self.bbox
        self.bbox_normalized = (
            max(0.0, min(1.0, float(x1) / frame_w)),
            max(0.0, min(1.0, float(y1) / frame_h)),
            max(0.0, min(1.0, float(x2) / frame_w)),
            max(0.0, min(1.0, float(y2) / frame_h)),
        )
        return self.bbox_normalized

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        if isinstance(self.pose, PoseKeypoints):
            res["pose"] = self.pose.to_dict()
        if isinstance(self.movement, MovementFeatures):
            res["movement"] = self.movement.to_dict()
        return res


@dataclass
class DetectionResult:
    """
    Structured detection result for a frame.
    Supports backwards compatibility while providing rich behavioural analytics.
    """
    camera_id: str = "camera_01"
    timestamp: str = ""
    detections: List[Union[Detection, PersonTrack]] = field(default_factory=list)
    person_count: int = 0
    processing_time_ms: float = 0.0
    inference_time_ms: Optional[float] = None
    frame_shape: Optional[Tuple[int, int]] = None
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    fall_alert: bool = False
    violence_probability: float = 0.0
    action_label: str = "normal"
    action_confidence: float = 0.0
    action_mode: str = "optical_flow_fallback"
    crowd_density: float = 0.0
    crowd_dispersion_rate: float = 0.0
    abnormal_activity_score: float = 0.0
    abnormal_reasons: List[str] = field(default_factory=list)
    model_status: str = "operational"
    error: Optional[str] = None

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        if self.person_count == 0 and self.detections:
            self.person_count = len(self.detections)
        if self.inference_time_ms is not None and self.processing_time_ms == 0.0:
            self.processing_time_ms = self.inference_time_ms
        if self.frame_shape is None and (self.frame_width is not None or self.frame_height is not None):
            self.frame_shape = (self.frame_height or 0, self.frame_width or 0)

    @property
    def bounding_boxes(self) -> List[Tuple[float, float, float, float]]:
        """Return list of bounding boxes for backwards compatibility."""
        boxes = []
        for d in self.detections:
            if hasattr(d, "bbox"):
                boxes.append(d.bbox)
            elif isinstance(d, dict) and "bbox" in d:
                boxes.append(tuple(d["bbox"]))
        return boxes

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["detections"] = [
            d.to_dict() if hasattr(d, "to_dict") else dict(d) for d in self.detections
        ]
        result["bounding_boxes"] = self.bounding_boxes
        return result


class SimpleTracker:
    """Centroid-based person tracker with ID assignment."""

    def __init__(self, max_disappeared: int = 30):
        self.next_id = 0
        self.tracks = {}  # {track_id: {'centroid': (cx, cy), 'confidence': conf, 'disappeared': 0}}
        self.max_disappeared = max_disappeared

    def update(self, detections: List[Any]) -> List[Any]:
        """Update tracks and assign IDs."""
        if not detections:
            self.tracks.clear()
            return []

        # Get current centroids
        current_centroids = {}
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det.bbox
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            current_centroids[i] = (cx, cy, det.confidence)

        # If no tracks, initialize all
        if not self.tracks:
            for idx, (cx, cy, conf) in current_centroids.items():
                self.tracks[self.next_id] = {
                    'centroid': (cx, cy),
                    'confidence': conf,
                    'disappeared': 0,
                }
                detections[idx].track_id = self.next_id
                self.next_id += 1
            return detections

        # Match current detections to existing tracks (greedy nearest centroid)
        used_dets = set()
        for track_id in list(self.tracks.keys()):
            old_centroid = self.tracks[track_id]['centroid']

            best_match = None
            best_dist = float('inf')

            for det_idx, (cx, cy, conf) in current_centroids.items():
                if det_idx in used_dets:
                    continue
                dist = np.sqrt((cx - old_centroid[0]) ** 2 + (cy - old_centroid[1]) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_match = det_idx

            # Match threshold: 50 pixels
            if best_match is not None and best_dist < 50:
                cx, cy, conf = current_centroids[best_match]
                self.tracks[track_id] = {
                    'centroid': (cx, cy),
                    'confidence': conf,
                    'disappeared': 0,
                }
                detections[best_match].track_id = track_id
                used_dets.add(best_match)
            else:
                self.tracks[track_id]['disappeared'] += 1

        # Remove stale tracks
        self.tracks = {
            tid: data for tid, data in self.tracks.items()
            if data['disappeared'] < self.max_disappeared
        }

        # Create new tracks for unmatched detections
        for det_idx, (cx, cy, conf) in current_centroids.items():
            if det_idx not in used_dets:
                self.tracks[self.next_id] = {
                    'centroid': (cx, cy),
                    'confidence': conf,
                    'disappeared': 0,
                }
                detections[det_idx].track_id = self.next_id
                self.next_id += 1

        return detections


class PersonDetector:
    """
    Production-grade Person Detector for Suraksha Netra.
    Supports YOLO26, YOLO11, and YOLOv8 models dynamically with ByteTrack tracking,
    YOLO pose estimation, VideoMAE action recognition, and behavioural analytics.
    """

    SUPPORTED_FAMILIES = ("yolo26", "yolo11", "yolov8", "yolov9", "yolov10")
    SUPPORTED_BACKENDS = ["cpu", "cuda"]

    def __init__(
        self,
        model_name: str = "yolov8n",
        confidence_threshold: float = 0.5,
        inference_resolution: int = 640,
        use_gpu: bool = False,
        enable_pose: Optional[bool] = None,
        tracker_type: str = "bytetrack",  # 'bytetrack' or 'simple'
        enable_action_recognition: bool = True,
        enable_behavior_analysis: bool = True,
        fallback_mode: bool = False,
    ):
        """
        Initialize detector.

        Args:
            model_name: YOLO model variant (e.g. 'yolo26n', 'yolo11n', 'yolov8n', 'yolov8s')
            confidence_threshold: Minimum detection confidence [0.0, 1.0]
            inference_resolution: Input size for YOLO (640, 1280)
            use_gpu: Attempt GPU acceleration via CUDA
            enable_pose: Enable 17-keypoint pose estimation (if None, reads ENABLE_POSE env var)
            tracker_type: Tracking algorithm ('bytetrack' or 'simple')
            enable_action_recognition: Enable temporal VideoMAE / motion action recognizer
            enable_behavior_analysis: Enable trajectory, crowd dispersion, and anomaly analysis
            fallback_mode: If True, do not raise on missing weights/libraries; operate in fallback mode
        """
        self.raw_model_name = model_name
        self.model_name = self._resolve_model_name(model_name)
        self.confidence_threshold = max(0.0, min(1.0, float(confidence_threshold)))
        self.inference_resolution = int(inference_resolution)
        self.use_gpu = bool(use_gpu)
        enable_pose_env = os.getenv("ENABLE_POSE", "true").strip().lower() in ("1", "true", "yes")
        self.enable_pose = bool(enable_pose if enable_pose is not None else enable_pose_env)
        self.tracker_type = tracker_type.lower()
        self.enable_action_recognition = bool(enable_action_recognition)
        self.enable_behavior_analysis = bool(enable_behavior_analysis)
        self.fallback_mode = bool(fallback_mode)

        self.device = "cuda" if self.use_gpu else "cpu"
        self.model = None
        self.is_loaded = False
        self.last_error: Optional[str] = None
        self.inference_error: bool = False

        # Initialize tracking algorithm
        if self.tracker_type == "simple":
            self.tracker = SimpleTracker()
        else:
            self.tracker = ByteTracker(track_thresh=self.confidence_threshold)

        # Initialize auxiliary AI engines
        self.pose_estimator = None
        if self.enable_pose:
            self._init_pose_estimator()

        self.action_recognizer = (
            ActionRecognizer(device=self.device) if self.enable_action_recognition else None
        )
        self.behavior_extractor = (
            BehaviorExtractor() if self.enable_behavior_analysis else None
        )

        self._load_model()

    @classmethod
    def _resolve_model_name(cls, name: str) -> str:
        """
        Dynamically map model name to valid weights file or identifier.
        Supports YOLO26, YOLO11, YOLO8 across all scales (n, s, m, l, x).
        """
        clean = name.strip()
        if clean.endswith(".pt") or clean.endswith(".onnx") or clean.endswith(".engine"):
            return clean

        return f"{clean}.pt"

    def _load_model(self):
        """Load YOLO model weights with graceful error handling and fallback."""
        try:
            from ultralytics import YOLO
        except ImportError as e:
            self.is_loaded = False
            self.last_error = f"Ultralytics library not installed: {e}"
            if self.fallback_mode:
                logger.warning(
                    f"Ultralytics library not installed ({e}). Running in fallback mode."
                )
                return
            raise ImportError(
                "ultralytics not installed. Install with: pip install ultralytics"
            ) from e

        from pathlib import Path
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

        try:
            self.model = YOLO(target_path)
            self.model.to(self.device)
            self.is_loaded = True
            self.last_error = None
            self.inference_error = False
            logger.info(f"Loaded model '{target_path}' on {self.device}")
        except Exception as e:
            self.is_loaded = False
            self.last_error = str(e)
            if self.fallback_mode:
                logger.warning(
                    f"Could not load weights for '{self.model_name}': {e}. "
                    f"Running in fallback mode."
                )
            else:
                logger.error(f"Failed to load model '{self.model_name}': {e}")
                raise

    def get_status(self) -> Dict[str, Any]:
        """
        Expose actual detector weights and inference status:
        {"model": self.model_name, "status": "loaded"|"unavailable"|"inference_error"|"not_initialized", "loaded": bool, "device": self.device}
        Never report YOLO status as READY merely because the module exists. Check actual weights loading.
        """
        if self.inference_error:
            return {
                "name": "YOLOv8 Person Detector",
                "model": self.model_name,
                "status": "inference_error",
                "readiness": "inference_error",
                "loaded": False,
                "device": self.device,
                "error": self.last_error or "Inference error occurred",
            }
        if self.is_loaded and self.model is not None:
            return {
                "name": "YOLOv8 Person Detector",
                "model": self.model_name,
                "status": "loaded",
                "readiness": "loaded",
                "loaded": True,
                "device": self.device,
                "error": None,
            }
        status_name = "unavailable" if self.fallback_mode else "not_initialized"
        return {
            "name": "YOLOv8 Person Detector",
            "model": self.model_name,
            "status": status_name,
            "readiness": status_name,
            "loaded": False,
            "device": self.device,
            "error": self.last_error or "Model weights not loaded",
        }

    @property
    def status(self) -> Dict[str, Any]:
        return self.get_status()

    def _init_pose_estimator(self):
        """Initialize pose estimation model."""
        # Map detector family to corresponding pose weights (e.g. yolo11n -> yolo11n-pose.pt)
        base = self.model_name.replace(".pt", "")
        if "pose" not in base:
            pose_model_name = f"{base}-pose.pt"
        else:
            pose_model_name = f"{base}.pt"

        self.pose_estimator = PoseEstimator(
            model_name=pose_model_name,
            device=self.device,
            confidence_threshold=self.confidence_threshold,
            fallback_on_missing=True,
        )

    def infer(
        self,
        frame: np.ndarray,
        camera_id: str = "camera_01",
        timestamp: Optional[str] = None,
        track: bool = True,
    ) -> DetectionResult:
        """
        Execute full CV perception pipeline on a single frame.

        Args:
            frame: Input frame as numpy array (H, W, C) in BGR or RGB format.
            camera_id: Camera stream identifier.
            timestamp: ISO-8601 timestamp string; auto-generated if None.
            track: Whether to apply tracking and ID assignment.

        Returns:
            DetectionResult populated with detections, bounding boxes (absolute & normalized),
            tracking IDs, pose postures, action recognition labels, and abnormal behaviour scores.
        """
        if timestamp is None:
            timestamp = datetime.now(timezone.utc).isoformat()

        start_time = time.perf_counter()

        # Validate input frame
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim not in (2, 3):
            err_msg = f"Invalid input frame: expected non-empty 2D/3D numpy array, got {type(frame)}"
            self.last_error = err_msg
            self.inference_error = True
            if not self.fallback_mode:
                raise ValueError(err_msg)
            return DetectionResult(
                camera_id=camera_id,
                timestamp=timestamp,
                detections=[],
                person_count=0,
                processing_time_ms=(time.perf_counter() - start_time) * 1000.0,
                frame_shape=(0, 0),
                abnormal_reasons=[f"invalid_input: {err_msg}"],
                model_status="fallback",
                error=err_msg,
            )

        frame_h, frame_w = frame.shape[:2]

        if self.model is None:
            if not self.fallback_mode:
                raise RuntimeError("Model not loaded")
            # Fail-soft structured error state: do NOT silently masquerade as normal zero-person detection
            logger.warning("PersonDetector inference called on unloaded model (running in fallback mode).")
            return DetectionResult(
                camera_id=camera_id,
                timestamp=timestamp,
                detections=[],
                person_count=0,
                processing_time_ms=(time.perf_counter() - start_time) * 1000.0,
                frame_shape=(frame_h, frame_w),
                abnormal_reasons=["detector_unloaded"],
                model_status="fallback",
                error="Model weights not loaded; detector operating in fallback mode.",
            )

        detections: List[Detection] = []

        try:
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                imgsz=self.inference_resolution,
                verbose=False,
            )
            result = results[0]

            if result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    if cls_id == 0:  # Class 0 in COCO is person
                        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                        conf = float(boxes.conf[i].item())

                        det = Detection(
                            class_name="person",
                            confidence=conf,
                            bbox=(float(x1), float(y1), float(x2), float(y2)),
                        )
                        # Compute normalized coordinates (0.0 - 1.0)
                        det.compute_normalized_bbox(frame_w, frame_h)
                        detections.append(det)

        except Exception as e:
            logger.error(f"Inference failed: {e}")
            if not self.fallback_mode:
                raise RuntimeError(f"YOLO inference failed: {e}") from e
            return DetectionResult(
                camera_id=camera_id,
                timestamp=timestamp,
                detections=[],
                person_count=0,
                processing_time_ms=(time.perf_counter() - start_time) * 1000.0,
                frame_shape=(frame_h, frame_w),
                abnormal_reasons=[f"inference_error: {str(e)}"],
                model_status="fallback",
                error=f"YOLO inference failed: {e}",
            )

        # 1. Apply Tracking (ByteTrack or SimpleTracker)
        if track and detections:
            detections = self.tracker.update(detections)

        # 2. Pose Estimation & Biomechanics
        fall_alert = False
        if self.enable_pose and self.pose_estimator is not None and detections:
            pose_results = self.pose_estimator.estimate(frame, detections)
            for i, det in enumerate(detections):
                if i < len(pose_results):
                    det.pose = pose_results[i]
                    if pose_results[i].is_fall:
                        fall_alert = True
        else:
            # Fallback heuristic fall check
            fall_alert = self._check_fall_heuristic(detections)

        # 3. Behavioral Dynamics & Abnormal Score
        abnormal_score = 0.0
        abnormal_reasons: List[str] = []
        crowd_density = 0.0
        crowd_dispersion = 0.0

        if self.enable_behavior_analysis and self.behavior_extractor is not None:
            detections, b_metrics = self.behavior_extractor.process(
                detections, frame_shape=(frame_h, frame_w)
            )
            abnormal_score = b_metrics["abnormal_activity_score"]
            abnormal_reasons = b_metrics["abnormal_reasons"]
            crowd_density = b_metrics["crowd_density"]
            crowd_dispersion = b_metrics["crowd_dispersion_rate"]

        # 4. Action & Violence Recognition
        action_label = "normal"
        violence_prob = 0.0
        action_conf = 0.0
        action_mode = "optical_flow_fallback"

        if self.enable_action_recognition and self.action_recognizer is not None:
            self.action_recognizer.push_frame(frame)
            action_res = self.action_recognizer.predict()
            violence_prob = action_res.violence_probability
            action_label = action_res.action_label
            action_conf = action_res.confidence
            action_mode = getattr(action_res, "mode", "optical_flow_fallback")

        processing_time_ms = (time.perf_counter() - start_time) * 1000.0

        return DetectionResult(
            camera_id=camera_id,
            timestamp=timestamp,
            detections=detections,
            person_count=len(detections),
            processing_time_ms=processing_time_ms,
            frame_shape=(frame_h, frame_w),
            fall_alert=fall_alert,
            violence_probability=violence_prob,
            action_label=action_label,
            action_confidence=action_conf,
            action_mode=action_mode,
            crowd_density=crowd_density,
            crowd_dispersion_rate=crowd_dispersion,
            abnormal_activity_score=abnormal_score,
            abnormal_reasons=abnormal_reasons,
            model_status="operational",
            error=None,
        )

    def _check_fall_heuristic(self, detections: List[Detection]) -> bool:
        """Simple aspect ratio fallback fall detector."""
        if not detections:
            return False
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            width = x2 - x1
            height = y2 - y1
            if height > 0:
                aspect_ratio = width / height
                if aspect_ratio > 1.5 and height < 150:
                    return True
        return False

    def reset_tracking(self):
        """Reset tracking, posture, and behavioural state (e.g. on stream change)."""
        if self.tracker_type == "simple":
            self.tracker = SimpleTracker()
        else:
            self.tracker.reset()

        if self.behavior_extractor is not None:
            self.behavior_extractor.reset()
        if self.action_recognizer is not None:
            self.action_recognizer.reset()

    def annotate(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """Annotate frame with detection boxes, skeletons, and badges."""
        return annotate_frame(frame, result)


class DetectionConfig:
    """Configuration builder for PersonDetector."""

    def __init__(self):
        self.model_name = "yolov8n"
        self.confidence_threshold = 0.5
        self.inference_resolution = 640
        self.use_gpu = False
        self.enable_pose = False
        self.tracker_type = "bytetrack"
        self.enable_action_recognition = True
        self.enable_behavior_analysis = True
        self.fallback_mode = False

    def with_model(self, name: str) -> "DetectionConfig":
        self.model_name = name
        return self

    def with_confidence(self, threshold: float) -> "DetectionConfig":
        self.confidence_threshold = max(0.0, min(1.0, threshold))
        return self

    def with_resolution(self, size: int) -> "DetectionConfig":
        self.inference_resolution = size
        return self

    def with_gpu(self, enabled: bool = True) -> "DetectionConfig":
        self.use_gpu = enabled
        return self

    def with_pose(self, enabled: bool = True) -> "DetectionConfig":
        self.enable_pose = enabled
        return self

    def with_tracker(self, tracker_type: str) -> "DetectionConfig":
        self.tracker_type = tracker_type
        return self

    def with_action_recognition(self, enabled: bool = True) -> "DetectionConfig":
        self.enable_action_recognition = enabled
        return self

    def with_behavior_analysis(self, enabled: bool = True) -> "DetectionConfig":
        self.enable_behavior_analysis = enabled
        return self

    def with_fallback_mode(self, enabled: bool = True) -> "DetectionConfig":
        self.fallback_mode = enabled
        return self

    def build(self) -> PersonDetector:
        return PersonDetector(
            model_name=self.model_name,
            confidence_threshold=self.confidence_threshold,
            inference_resolution=self.inference_resolution,
            use_gpu=self.use_gpu,
            enable_pose=self.enable_pose,
            tracker_type=self.tracker_type,
            enable_action_recognition=self.enable_action_recognition,
            enable_behavior_analysis=self.enable_behavior_analysis,
            fallback_mode=self.fallback_mode,
        )
