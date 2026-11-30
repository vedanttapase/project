"""
Suraksha Netra CV Module
Production-grade computer vision for public safety monitoring.
Integrates YOLO detection, ByteTrack tracking, 17-keypoint pose estimation,
VideoMAE action recognition, and behavioural dynamics extraction.
"""

from .models import (
    COCO_KEYPOINTS,
    SKELETON_PAIRS,
    Keypoint,
    PoseKeypoints,
    MovementFeatures,
    PersonTrack,
    FrameInferenceResult,
    annotate_frame,
)
from .bytetrack import (
    ByteTracker,
    TrackState,
    STrack,
    KalmanFilter,
)
from .pose import (
    PoseEstimator,
    compute_body_tilt_angle,
    compute_aspect_ratio,
    classify_posture,
    calculate_fall_indicator,
    estimate_pose_from_bbox,
)
from .videomae import (
    ActionRecognizer,
    ActionRecognitionResult,
)
from .behavior import (
    BehaviorExtractor,
)
from .detector import (
    PersonDetector,
    Detection,
    DetectionResult,
    DetectionConfig,
    SimpleTracker,
)

__version__ = "0.2.0"

__all__ = [
    # Core Detector
    "PersonDetector",
    "Detection",
    "DetectionResult",
    "DetectionConfig",
    "SimpleTracker",
    # Tracker
    "ByteTracker",
    "TrackState",
    "STrack",
    "KalmanFilter",
    # Pose & Biomechanics
    "PoseEstimator",
    "PoseKeypoints",
    "Keypoint",
    "COCO_KEYPOINTS",
    "SKELETON_PAIRS",
    "compute_body_tilt_angle",
    "compute_aspect_ratio",
    "classify_posture",
    "calculate_fall_indicator",
    "estimate_pose_from_bbox",
    # Action Recognition
    "ActionRecognizer",
    "ActionRecognitionResult",
    # Behavioural Analytics
    "BehaviorExtractor",
    "MovementFeatures",
    # Data Contracts & Visualization
    "PersonTrack",
    "FrameInferenceResult",
    "annotate_frame",
]
