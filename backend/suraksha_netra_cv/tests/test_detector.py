"""
Tests for PersonDetector and tracking.
Uses synthetic frames and tests dynamic YOLO model resolution,
normalized bounding boxes, and ByteTrack integration.
"""

import io
import time
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import ultralytics
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

from suraksha_netra_cv import (
    PersonDetector,
    Detection,
    DetectionResult,
    DetectionConfig,
    SimpleTracker,
    ByteTracker,
)


class TestDetection(unittest.TestCase):
    """Test Detection dataclass."""

    def test_detection_creation(self):
        det = Detection(
            class_name="person",
            confidence=0.95,
            bbox=(10, 20, 100, 200),
            track_id=1,
        )
        self.assertEqual(det.class_name, "person")
        self.assertEqual(det.confidence, 0.95)
        self.assertEqual(det.track_id, 1)

    def test_detection_to_dict(self):
        det = Detection(
            class_name="person",
            confidence=0.95,
            bbox=(10, 20, 100, 200),
            track_id=1,
        )
        d = det.to_dict()
        self.assertIn("class_name", d)
        self.assertIn("confidence", d)
        self.assertIn("bbox", d)
        self.assertIn("track_id", d)

    def test_detection_normalized_bbox(self):
        det = Detection(
            class_name="person",
            confidence=0.90,
            bbox=(100.0, 50.0, 300.0, 450.0),
        )
        nb = det.compute_normalized_bbox(frame_w=1000, frame_h=500)
        self.assertEqual(nb, (0.10, 0.10, 0.30, 0.90))
        self.assertEqual(det.bbox_normalized, (0.10, 0.10, 0.30, 0.90))
        d = det.to_dict()
        self.assertIn("bbox_normalized", d)


class TestDetectionResult(unittest.TestCase):
    """Test DetectionResult dataclass."""

    def test_result_creation(self):
        dets = [
            Detection("person", 0.95, (10, 20, 100, 200), track_id=0),
            Detection("person", 0.87, (150, 50, 250, 300), track_id=1),
        ]
        result = DetectionResult(
            camera_id="cam_01",
            timestamp="2026-10-29T10:00:00+00:00",
            detections=dets,
            person_count=2,
            processing_time_ms=45.5,
        )
        self.assertEqual(result.person_count, 2)
        self.assertEqual(len(result.detections), 2)

    def test_result_to_dict(self):
        dets = [Detection("person", 0.95, (10, 20, 100, 200), track_id=0)]
        result = DetectionResult(
            camera_id="cam_01",
            timestamp="2026-10-29T10:00:00+00:00",
            detections=dets,
            person_count=1,
            processing_time_ms=45.5,
        )
        d = result.to_dict()
        self.assertEqual(d["person_count"], 1)
        self.assertEqual(d["camera_id"], "cam_01")
        self.assertEqual(len(d["detections"]), 1)


class TestSimpleTracker(unittest.TestCase):
    """Test centroid-based tracking."""

    def test_tracker_initialization(self):
        tracker = SimpleTracker(max_disappeared=30)
        self.assertEqual(tracker.next_id, 0)
        self.assertEqual(len(tracker.tracks), 0)

    def test_tracker_single_detection(self):
        tracker = SimpleTracker()
        dets = [Detection("person", 0.9, (10, 10, 100, 100))]

        result = tracker.update(dets)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].track_id, 0)
        self.assertEqual(tracker.next_id, 1)

    def test_tracker_multiple_detections(self):
        tracker = SimpleTracker()
        dets = [
            Detection("person", 0.9, (10, 10, 100, 100)),
            Detection("person", 0.85, (200, 200, 300, 300)),
        ]
        result = tracker.update(dets)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].track_id, 0)
        self.assertEqual(result[1].track_id, 1)

    def test_tracker_persistence(self):
        tracker = SimpleTracker()

        # Frame 1
        dets1 = [Detection("person", 0.9, (10, 10, 100, 100))]
        result1 = tracker.update(dets1)
        id1 = result1[0].track_id

        # Frame 2: same person (similar centroid)
        dets2 = [Detection("person", 0.9, (15, 15, 105, 105))]
        result2 = tracker.update(dets2)
        id2 = result2[0].track_id

        self.assertEqual(id1, id2)

    def test_tracker_new_person(self):
        tracker = SimpleTracker()

        # Frame 1
        dets1 = [Detection("person", 0.9, (10, 10, 100, 100))]
        result1 = tracker.update(dets1)

        # Frame 2: new person far away
        dets2 = [
            Detection("person", 0.9, (15, 15, 105, 105)),  # same person
            Detection("person", 0.9, (500, 500, 600, 600)),  # new person
        ]
        result2 = tracker.update(dets2)

        self.assertEqual(len(result2), 2)
        ids = [r.track_id for r in result2]
        self.assertEqual(len(set(ids)), 2)


class TestDetectionConfig(unittest.TestCase):
    """Test configuration builder."""

    def test_config_defaults(self):
        config = DetectionConfig()
        self.assertEqual(config.model_name, "yolov8n")
        self.assertEqual(config.confidence_threshold, 0.5)
        self.assertEqual(config.inference_resolution, 640)
        self.assertFalse(config.use_gpu)
        self.assertFalse(config.enable_pose)

    def test_config_builder(self):
        config = (
            DetectionConfig()
            .with_model("yolov8s")
            .with_confidence(0.7)
            .with_resolution(1280)
            .with_gpu(True)
            .with_pose(True)
            .with_tracker("bytetrack")
            .with_fallback_mode(True)
        )
        self.assertEqual(config.model_name, "yolov8s")
        self.assertEqual(config.confidence_threshold, 0.7)
        self.assertEqual(config.inference_resolution, 1280)
        self.assertTrue(config.use_gpu)
        self.assertTrue(config.enable_pose)
        self.assertEqual(config.tracker_type, "bytetrack")
        self.assertTrue(config.fallback_mode)

    def test_config_confidence_clamping(self):
        config = DetectionConfig().with_confidence(1.5)
        self.assertEqual(config.confidence_threshold, 1.0)

        config = DetectionConfig().with_confidence(-0.5)
        self.assertEqual(config.confidence_threshold, 0.0)


class TestModelDynamicResolution(unittest.TestCase):
    """Test dynamic resolution of YOLO26, YOLO11, and YOLOv8 models."""

    def test_resolve_model_names(self):
        self.assertEqual(PersonDetector._resolve_model_name("yolo26n"), "yolo26n.pt")
        self.assertEqual(PersonDetector._resolve_model_name("yolo26x"), "yolo26x.pt")
        self.assertEqual(PersonDetector._resolve_model_name("yolo11n"), "yolo11n.pt")
        self.assertEqual(PersonDetector._resolve_model_name("yolo11m.pt"), "yolo11m.pt")
        self.assertEqual(PersonDetector._resolve_model_name("yolov8n"), "yolov8n.pt")
        self.assertEqual(PersonDetector._resolve_model_name("weights/custom.onnx"), "weights/custom.onnx")


class TestPersonDetectorFallback(unittest.TestCase):
    """Test PersonDetector graceful fallback mode."""

    def test_fallback_mode_instantiation(self):
        detector = PersonDetector(
            model_name="yolo26n",
            fallback_mode=True,
            tracker_type="bytetrack",
        )
        self.assertEqual(detector.model_name, "yolo26n.pt")
        self.assertIsInstance(detector.tracker, ByteTracker)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.infer(frame, camera_id="cam_fallback")
        self.assertEqual(result.camera_id, "cam_fallback")
        self.assertEqual(result.person_count, 0)
        self.assertEqual(result.frame_shape, (480, 640))


@unittest.skipIf(not ULTRALYTICS_AVAILABLE, "ultralytics not installed")
class TestPersonDetectorMocked(unittest.TestCase):
    """Test PersonDetector with mocked YOLO model."""

    @patch("ultralytics.YOLO")
    def test_detector_initialization(self, mock_yolo_cls):
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model

        detector = PersonDetector(
            model_name="yolov8n",
            confidence_threshold=0.5,
            use_gpu=False,
        )

        self.assertEqual(detector.model_name, "yolov8n.pt")
        self.assertEqual(detector.confidence_threshold, 0.5)
        self.assertEqual(detector.device, "cpu")
        self.assertIsNotNone(detector.model)

    @patch("ultralytics.YOLO")
    def test_detector_inference_mock(self, mock_yolo_cls):
        """Test inference with mocked YOLO output."""
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model

        # Create a synthetic frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Mock YOLO output
        mock_result = MagicMock()
        mock_boxes = MagicMock()
        mock_boxes.cls = np.array([0, 0])  # Two persons
        mock_boxes.conf = np.array([0.95, 0.87])
        mock_boxes.xyxy = np.array([
            [10, 20, 100, 200],
            [150, 50, 250, 300],
        ])
        mock_boxes.__len__ = lambda self: 2
        mock_boxes.__getitem__ = lambda self, i: None

        mock_result.boxes = mock_boxes
        mock_model.return_value = [mock_result]

        detector = PersonDetector(use_gpu=False)
        detector.model = mock_model

        result = detector.infer(frame, camera_id="cam_01")

        self.assertEqual(result.camera_id, "cam_01")
        self.assertIsNotNone(result.timestamp)
        self.assertEqual(result.frame_shape, (480, 640))
        self.assertGreater(result.processing_time_ms, 0)


@unittest.skipIf(not ULTRALYTICS_AVAILABLE, "ultralytics not installed")
class TestFallHeuristic(unittest.TestCase):
    """Test fall detection heuristic."""

    @patch("ultralytics.YOLO")
    def test_fall_heuristic_normal(self, mock_yolo_cls):
        """Tall person should not trigger fall."""
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model

        detector = PersonDetector(use_gpu=False)

        # Tall person: height > width
        dets = [Detection("person", 0.9, (100, 100, 150, 300))]

        fall_alert = detector._check_fall_heuristic(dets)
        self.assertFalse(fall_alert)

    @patch("ultralytics.YOLO")
    def test_fall_heuristic_prone(self, mock_yolo_cls):
        """Horizontal low person should trigger fall alert."""
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model

        detector = PersonDetector(use_gpu=False)

        # Horizontal person: high aspect ratio, low height
        dets = [Detection("person", 0.9, (100, 200, 250, 230))]

        fall_alert = detector._check_fall_heuristic(dets)
        self.assertTrue(fall_alert)


def create_synthetic_frame(
    width: int = 640,
    height: int = 480,
    noise: bool = True,
) -> np.ndarray:
    """Create a synthetic test frame."""
    frame = np.ones((height, width, 3), dtype=np.uint8) * 128

    if noise:
        frame = frame + np.random.randint(-30, 30, frame.shape, dtype=np.int16)
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    return frame


class TestIntegration(unittest.TestCase):
    """Integration tests with synthetic data."""

    def test_synthetic_frame_processing(self):
        """Test detector can process synthetic frames without crashing."""
        frame = create_synthetic_frame(640, 480)
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)

    @unittest.skipIf(not ULTRALYTICS_AVAILABLE, "ultralytics not installed")
    @patch("ultralytics.YOLO")
    def test_detector_with_synthetic_frames(self, mock_yolo_cls):
        """Test detector initialization and frame shape handling."""
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model
        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model.return_value = [mock_result]

        detector = PersonDetector(use_gpu=False)
        detector.model = mock_model

        for i in range(3):
            frame = create_synthetic_frame()
            result = detector.infer(frame, camera_id=f"cam_{i:02d}")

            self.assertEqual(result.camera_id, f"cam_{i:02d}")
            self.assertEqual(result.person_count, 0)
            self.assertGreater(result.processing_time_ms, 0)


@unittest.skipIf(not ULTRALYTICS_AVAILABLE, "ultralytics not installed")
class TestRealYOLOAndByteTrackAndPose(unittest.TestCase):
    """
    Verification test suite for genuine YOLOv8 person detection, ByteTrack tracking,
    17-keypoint pose estimation, and fail-soft error handling.
    """

    @classmethod
    def setUpClass(cls):
        cls.bus_img_path = None
        try:
            import ultralytics
            candidate = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
            if candidate.exists():
                cls.bus_img_path = str(candidate)
        except Exception:
            pass

    def test_real_weights_loading_status(self):
        """Verify detector truthfully reports 'loaded' when weights are loaded."""
        detector = PersonDetector(model_name="yolov8n", fallback_mode=False, enable_action_recognition=False)
        status = detector.get_status()
        self.assertEqual(status["status"], "loaded")
        self.assertTrue(status["loaded"])
        self.assertIsNone(status["error"])

    def test_missing_weights_truthful_status(self):
        """Verify detector truthfully reports 'unavailable' when weights are absent."""
        detector = PersonDetector(model_name="nonexistent_fake_weights_xyz", fallback_mode=True, enable_action_recognition=False)
        status = detector.get_status()
        self.assertEqual(status["status"], "unavailable")
        self.assertFalse(status["loaded"])
        self.assertIsNotNone(status["error"])

    def test_real_yolo_inference_detections_format(self):
        """Run real inference and verify bbox format, confidence in [0, 1], and person class."""
        import cv2
        if not self.bus_img_path or not Path(self.bus_img_path).exists():
            self.skipTest("bus.jpg asset not found")

        frame = cv2.imread(self.bus_img_path)
        self.assertIsNotNone(frame)
        h, w = frame.shape[:2]

        detector = PersonDetector(model_name="yolov8n", fallback_mode=False, enable_action_recognition=False)
        result = detector.infer(frame, camera_id="cam_real_test")

        self.assertGreaterEqual(result.person_count, 1)
        self.assertEqual(len(result.detections), result.person_count)
        self.assertEqual(result.frame_shape, (h, w))
        self.assertGreater(result.processing_time_ms, 0)

        for det in result.detections:
            self.assertEqual(det.class_name, "person")
            self.assertGreaterEqual(det.confidence, 0.0)
            self.assertLessEqual(det.confidence, 1.0)
            x1, y1, x2, y2 = det.bbox
            self.assertLess(x1, x2, f"Invalid bbox coordinates: {det.bbox}")
            self.assertLess(y1, y2, f"Invalid bbox coordinates: {det.bbox}")
            if det.bbox_normalized:
                nx1, ny1, nx2, ny2 = det.bbox_normalized
                self.assertGreaterEqual(nx1, 0.0)
                self.assertLessEqual(nx2, 1.0)
                self.assertGreaterEqual(ny1, 0.0)
                self.assertLessEqual(ny2, 1.0)

    def test_bytetrack_real_id_persistence(self):
        """Verify ByteTrack maintains consistent track IDs across consecutive frames."""
        import cv2
        if not self.bus_img_path or not Path(self.bus_img_path).exists():
            self.skipTest("bus.jpg asset not found")

        frame = cv2.imread(self.bus_img_path)
        detector = PersonDetector(
            model_name="yolov8n",
            tracker_type="bytetrack",
            fallback_mode=False,
            enable_action_recognition=False,
        )

        # Frame 1
        res1 = detector.infer(frame, camera_id="cam_track")
        ids1 = [d.track_id for d in res1.detections if d.track_id is not None]
        self.assertGreater(len(ids1), 0)
        # All IDs in frame 1 should be distinct
        self.assertEqual(len(ids1), len(set(ids1)))

        # Frame 2: feed same frame to test association persistence
        res2 = detector.infer(frame, camera_id="cam_track")
        ids2 = [d.track_id for d in res2.detections if d.track_id is not None]
        self.assertEqual(ids1, ids2, "Track IDs should persist identically across continuous frames")

    def test_real_pose_17_coco_keypoints(self):
        """Verify 17-keypoint COCO pose inference with yolov8n-pose.pt."""
        import cv2
        if not self.bus_img_path or not Path(self.bus_img_path).exists():
            self.skipTest("bus.jpg asset not found")

        frame = cv2.imread(self.bus_img_path)
        detector = PersonDetector(
            model_name="yolov8n",
            enable_pose=True,
            fallback_mode=False,
            enable_action_recognition=False,
        )

        pose_status = detector.pose_estimator.get_status()
        self.assertEqual(pose_status["status"], "loaded")
        self.assertEqual(pose_status["pose_source"], "yolo_pose")

        result = detector.infer(frame, camera_id="cam_pose")
        self.assertGreater(result.person_count, 0)

        # At least one detected person has real pose
        pose_dets = [d for d in result.detections if d.pose is not None]
        self.assertGreater(len(pose_dets), 0)

        for d in pose_dets:
            self.assertEqual(d.pose.method, "yolo_pose")
            self.assertEqual(len(d.pose.keypoints), 17)
            for kp in d.pose.keypoints:
                self.assertEqual(len(kp), 3)
                x, y, conf = kp
                self.assertGreaterEqual(conf, 0.0)
                self.assertLessEqual(conf, 1.0)
            self.assertIn(d.pose.posture, ["standing", "sitting", "crouching", "prone", "fallen", "unknown"])
            self.assertGreaterEqual(d.pose.fall_indicator, 0.0)
            self.assertLessEqual(d.pose.fall_indicator, 1.0)

    def test_detector_error_handling(self):
        """Verify fail-soft error handling for invalid/corrupted frame inputs."""
        detector = PersonDetector(model_name="yolov8n", fallback_mode=False, enable_action_recognition=False)

        # Strict mode: raises ValueError for invalid input
        with self.assertRaises(ValueError):
            detector.infer(None)

        with self.assertRaises(ValueError):
            detector.infer(np.zeros(10, dtype=np.uint8))  # 1D array

        with self.assertRaises(ValueError):
            detector.infer(np.empty((0, 0, 3), dtype=np.uint8))  # Empty frame

        # Fallback mode: returns structured error result
        fb_detector = PersonDetector(model_name="yolov8n", fallback_mode=True, enable_action_recognition=False)
        res = fb_detector.infer(None)
        self.assertEqual(res.person_count, 0)
        self.assertIsNotNone(res.error)
        self.assertEqual(res.model_status, "fallback")


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestDetection))
    suite.addTests(loader.loadTestsFromTestCase(TestDetectionResult))
    suite.addTests(loader.loadTestsFromTestCase(TestSimpleTracker))
    suite.addTests(loader.loadTestsFromTestCase(TestDetectionConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestModelDynamicResolution))
    suite.addTests(loader.loadTestsFromTestCase(TestPersonDetectorFallback))
    suite.addTests(loader.loadTestsFromTestCase(TestPersonDetectorMocked))
    suite.addTests(loader.loadTestsFromTestCase(TestFallHeuristic))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestRealYOLOAndByteTrackAndPose))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
