"""Camera worker tests against a real video file read through OpenCV.

The inference path uses ColourSegmentationDetector below. It is a TEST DOUBLE, not YOLO:
it derives boxes from the green pixels of each real frame so the worker -> tracker ->
event pipeline -> store plumbing can run without ultralytics or weights. The real
PersonDetector is exercised on the Windows machine, not here.
"""

import base64
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from camera_worker import CameraWorker, annotate, source_from_text  # noqa: E402
from support import StoreFixture  # noqa: E402

ZONE = [[100, 0], [300, 0], [300, 240], [100, 240]]


class ColourSegmentationDetector:
    """TEST DOUBLE standing in for YOLO. Finds green rectangles in the actual frame pixels."""

    def __init__(self):
        self._next_id = 1
        self._ids = {}

    def reset_tracking(self):
        self._ids = {}
        self._next_id = 1

    def infer(self, frame, camera_id="x", track=True):
        mask = (frame[:, :, 1] > 200) & (frame[:, :, 0] < 80) & (frame[:, :, 2] < 80)
        ys, xs = np.nonzero(mask)
        detections = []
        if xs.size:
            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
            tid = self._ids.setdefault("box", self._next_id)
            self._next_id = max(self._next_id, tid + 1)
            detections.append(SimpleNamespace(class_name="person", confidence=0.9,
                                              bbox=(x1, y1, x2, y2), track_id=tid))
        return SimpleNamespace(detections=detections, person_count=len(detections))


def write_video(path: Path, frames: int = 40, moving: bool = True) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240))
    assert writer.isOpened(), "could not create the test video"
    for i in range(frames):
        img = np.full((240, 320, 3), 60, np.uint8)
        x = i * 3 if moving else 20
        cv2.rectangle(img, (x, 50), (x + 40, 120), (0, 255, 0), -1)
        writer.write(img)
    writer.release()


def wait_for(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


class WorkerTestCase(unittest.TestCase):
    def setUp(self):
        self.fx = StoreFixture()
        self.tmp = Path(self.fx.root)
        self.events = []

    def tearDown(self):
        self.fx.close()

    def on_event(self, message):
        self.events.append(message)


class TestSourceParsing(unittest.TestCase):
    def test_digits_are_devices_everything_else_is_a_stream(self):
        self.assertEqual(source_from_text("0"), 0)
        self.assertEqual(source_from_text("2"), 2)
        self.assertEqual(source_from_text("rtsp://h/x"), "rtsp://h/x")
        self.assertEqual(source_from_text("C:/clips/a.avi"), "C:/clips/a.avi")


class TestCaptureOnlyWorker(WorkerTestCase):
    def test_streams_real_frames_publishes_live_jpeg_and_cleans_up(self):
        video = self.tmp / "clip.avi"
        write_video(video, frames=200)  # 200 frames paced at 20 fps: about 10 seconds of streaming
        worker = CameraWorker(camera_id="cam-a", source=str(video), store=self.fx.store,
                              detector=None, on_event=self.on_event, pace_fps=20)
        worker.start()
        self.assertTrue(wait_for(lambda: worker.status()["frames_read"] > 5))
        status = worker.status()
        self.assertEqual(status["state"], "streaming")
        self.assertFalse(status["inference_enabled"])
        self.assertIsNone(status["people_count"])  # no inference: no count is reported
        self.assertTrue(wait_for(lambda: any(m["type"] == "frame" for m in self.events)))
        frame_msg = next(m for m in self.events if m["type"] == "frame")
        jpeg = base64.b64decode(frame_msg["data"]["jpeg_base64"])
        self.assertEqual(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape, (240, 320, 3))
        worker.stop()
        worker.join(10)
        self.assertFalse(worker.is_alive())
        self.assertEqual(worker.status()["state"], "stopped")

    def test_missing_source_reports_error_and_stop_interrupts_backoff(self):
        worker = CameraWorker(camera_id="cam-b", source=str(self.tmp / "missing.avi"),
                              store=self.fx.store, detector=None, on_event=self.on_event)
        worker.start()
        self.assertTrue(wait_for(lambda: worker.status()["state"] == "reconnecting"))
        self.assertIn("could not open", worker.status()["last_error"])
        started = time.monotonic()
        worker.stop()
        worker.join(10)
        self.assertFalse(worker.is_alive())
        self.assertLess(time.monotonic() - started, 5.0)  # stop does not wait out the backoff

    def test_status_changes_are_published_as_events(self):
        worker = CameraWorker(camera_id="cam-c", source=str(self.tmp / "missing.avi"),
                              store=self.fx.store, detector=None, on_event=self.on_event)
        worker.start()
        self.assertTrue(wait_for(lambda: any(m["type"] == "camera_status" and m["data"]["state"] == "reconnecting"
                                             for m in self.events)))
        worker.stop()
        worker.join(10)


class TestInferenceWorker(WorkerTestCase):
    def test_real_frames_to_tracks_to_incident_and_evidence(self):
        video = self.tmp / "walk.avi"
        write_video(video, frames=40, moving=True)
        self.fx.store.create_rule("Gate zone", "restricted_zone", {"polygon": ZONE}, "High")
        worker = CameraWorker(camera_id="cam-d", source=str(video), store=self.fx.store,
                              detector=ColourSegmentationDetector(), on_event=self.on_event, pace_fps=20)
        worker.start()
        self.assertTrue(wait_for(lambda: any(m["type"] == "incident" for m in self.events)))
        worker.stop()
        worker.join(15)
        self.assertFalse(worker.is_alive())

        incident = next(m["data"] for m in self.events if m["type"] == "incident")
        self.assertEqual(incident["type"], "restricted_zone_entry")
        self.assertEqual(incident["camera"], "cam-d")
        self.assertEqual(incident["events"][0]["details"]["track_id"], 1)
        data, mime = self.fx.store.evidence_bytes(incident["evidence"][0]["id"])
        self.assertEqual(mime, "image/jpeg")
        self.assertEqual(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape, (240, 320, 3))

        detections = [m["data"] for m in self.events if m["type"] == "detections"]
        self.assertTrue(detections)
        self.assertTrue(all(d["people_count"] in (0, 1) for d in detections))
        status = worker.status()
        self.assertTrue(status["inference_enabled"])
        self.assertGreater(status["frames_processed"], 0)
        self.assertIsNotNone(status["latency_ms"])
        stored = self.fx.store.detection_history(camera_id="cam-d")
        self.assertTrue(stored)  # real detections were persisted

    def test_inference_failure_is_reported_not_counted_as_zero_people(self):
        class Broken:
            def reset_tracking(self):
                pass

            def infer(self, frame, camera_id="x", track=True):
                raise RuntimeError("model exploded")

        video = self.tmp / "clip.avi"
        write_video(video, frames=60)
        worker = CameraWorker(camera_id="cam-e", source=str(video), store=self.fx.store,
                              detector=Broken(), on_event=self.on_event)
        worker.start()
        self.assertTrue(wait_for(lambda: "inference failed" in (worker.status()["last_error"] or "")))
        status = worker.status()
        self.assertIsNone(status["people_count"])
        self.assertEqual(status["frames_processed"], 0)
        worker.stop()
        worker.join(10)


class TestAnnotation(unittest.TestCase):
    def test_boxes_and_ids_are_drawn_on_a_copy(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        det = SimpleNamespace(bbox=(10, 10, 50, 60), track_id=7, confidence=0.91)
        out = annotate(frame, [det], 1)
        self.assertEqual(frame.sum(), 0)          # original untouched
        self.assertGreater(out.sum(), 0)          # box and label drawn


if __name__ == "__main__":
    unittest.main()
