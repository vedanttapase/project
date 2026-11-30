"""Persistent per-camera processing workers.

Pipeline for each worker:
    OpenCV capture -> YOLO detector with tracker -> event pipeline -> product store -> incidents
                                 \\-> annotated frame for live view (WebSocket)

Rules that the code enforces:
- A camera has at most one worker. Starting a running camera returns its existing status.
- Stopping joins the thread and releases the capture device. Nothing is left running.
- Status is only "streaming" after a frame was actually read from the source.
- If inference raises, the error is recorded. Zero detections are never reported in its place.
- Reconnection uses exponential backoff, capped, and is interruptible by stop().
- Tracking state belongs to the worker (each camera has its own detector instance), so IDs
  from one camera never mix with another.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable

import cv2
import numpy as np

from event_engine import TrackObservation
from event_pipeline import CameraEventPipeline, PipelineError, encode_jpeg
from female_safety import FemaleSafetyAnalyzer, FemaleSafetyResult

log = logging.getLogger("suraksha.worker")

STATES = ("stopped", "connecting", "streaming", "reconnecting", "error")
MAX_CONSECUTIVE_READ_FAILURES = 30
BACKOFF_START_SECONDS = 1.0
BACKOFF_MAX_SECONDS = 30.0
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 5000
PERSIST_INTERVAL_SECONDS = 1.0
LIVE_FRAME_INTERVAL_SECONDS = 0.2  # about 5 annotated frames per second to the dashboard


def source_from_text(text: str) -> int | str:
    """Digits mean a local device index (webcam or USB). Anything else is a stream URL or file."""
    return int(text) if text.isdigit() else text


def open_capture(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, int):
        # DirectShow opens Windows webcams far faster and more reliably than the default backend.
        capture = cv2.VideoCapture(source, getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY))
    else:
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    for prop_name, value in (("CAP_PROP_OPEN_TIMEOUT_MSEC", OPEN_TIMEOUT_MS),
                             ("CAP_PROP_READ_TIMEOUT_MSEC", READ_TIMEOUT_MS)):
        prop = getattr(cv2, prop_name, None)
        if prop is not None:
            capture.set(prop, value)
    return capture


def annotate(frame: np.ndarray, detections: list[Any], people_count: int | None) -> np.ndarray:
    """Draw real detection boxes and tracking IDs on a copy of the frame."""
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID {det.track_id} {det.confidence:.2f}" if det.track_id is not None else f"{det.confidence:.2f}"
        cv2.putText(out, label, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if people_count is not None:
        cv2.putText(out, f"People: {people_count}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


class CameraWorker(threading.Thread):
    def __init__(self, *, camera_id: str, source: int | str, store, detector=None,
                 on_event: Callable[[dict], None] | None = None,
                 inference_stride: int = 1, pace_fps: float | None = None,
                 name: str | None = None) -> None:
        super().__init__(name=name or f"camera-{camera_id[:8]}", daemon=True)
        self.camera_id = camera_id
        self.camera_name = name or camera_id
        self.source = source
        self.store = store
        self.detector = detector  # None means capture-only; status reports inference_enabled=False
        self.on_event = on_event or (lambda message: None)
        self.inference_stride = max(1, int(inference_stride))
        # Recorded files are read as fast as possible unless paced. Live cameras pace themselves.
        self._pace_interval = (1.0 / pace_fps) if pace_fps else None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._rule_reload = threading.Event()
        self._status: dict[str, Any] = {
            "camera_id": camera_id,
            "state": "connecting",
            "source_type": "device" if isinstance(source, int) else "stream_or_file",
            "inference_enabled": detector is not None,
            "pose_enabled": bool(getattr(detector, "enable_pose", False)) if detector else False,
            "pose_mode": (
                detector.pose_estimator.get_status().get("inference_mode", "bbox_heuristic")
                if (detector and getattr(detector, "pose_estimator", None))
                else "disabled"
            ),
            "connected_at": None,
            "last_frame_at": None,
            "last_error": None,
            "fps": 0.0,
            "latency_ms": None,
            "people_count": None,
            "frames_read": 0,
            "frames_processed": 0,
            "reconnects": 0,
            "rule_count": 0,
            "updated_at": _iso_now(),
        }
        self._frame_times: deque[float] = deque(maxlen=120)
        self._latest_jpeg: bytes | None = None
        self._latest_jpeg_at = 0.0
        self.female_safety_analyzer = FemaleSafetyAnalyzer()
        self.pipeline = CameraEventPipeline(store, camera_id, on_incident=self._incident_callback)

    # ------------------------------------------------------------ public control

    def stop(self) -> None:
        self._stop_event.set()

    def request_rule_reload(self) -> None:
        self._rule_reload.set()

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    # ------------------------------------------------------------ internals

    def _set(self, **fields: Any) -> None:
        changed = False
        with self._lock:
            for key, value in fields.items():
                if self._status.get(key) != value:
                    self._status[key] = value
                    changed = True
            if changed:
                self._status["updated_at"] = _iso_now()
        if changed:
            st = self.status()
            self.on_event({"type": "camera_status", "data": st})
            self.on_event({
                "type": "camera_status",
                "channel": "cameras:status",
                "camera_id": self.camera_id,
                "payload": st,
                "timestamp": _iso_now(),
            })

    def _incident_callback(self, incident: dict) -> None:
        self.on_event({"type": "incident", "data": incident})
        ev_id = incident["evidence"][0]["id"] if incident.get("evidence") else None
        events = incident.get("events", [])
        event_id = events[0]["id"] if events else None
        cam_id = incident.get("camera", self.camera_id)
        cam_name = getattr(self, "camera_name", None) or cam_id
        self.on_event({
            "type": "alert",
            "channel": "alerts",
            "camera_id": self.camera_id,
            "payload": {
                "id": f"alt_{incident['id']}",
                "incident_id": incident["id"],
                "event_id": event_id,
                "detection_id": f"det_{ev_id or incident['id']}",
                "camera_id": cam_id,
                "camera_name": cam_name,
                "type": incident.get("type", "intrusion"),
                "severity": incident.get("severity", "medium").lower(),
                "status": "new",
                "message": incident.get("note") or f"{incident.get('type')} detected on {cam_name}",
                "timestamp": incident.get("created_at", _iso_now()),
                "snapshot_url": f"/api/evidence/{ev_id}" if ev_id else None,
            },
            "timestamp": _iso_now(),
        })

    def run(self) -> None:
        backoff = BACKOFF_START_SECONDS
        try:
            self.pipeline.reload()
            self._set(rule_count=self.pipeline.rule_count)
            while not self._stop_event.is_set():
                self._set(state="connecting")
                capture = open_capture(self.source)
                if not capture.isOpened():
                    capture.release()
                    self._set(state="reconnecting", last_error="could not open the camera source")
                    self._wait(backoff)
                    backoff = min(backoff * 2, BACKOFF_MAX_SECONDS)
                    self._bump_reconnects()
                    continue
                backoff = BACKOFF_START_SECONDS
                try:
                    self._stream(capture)
                finally:
                    capture.release()  # always released, including on stop()
                if self._stop_event.is_set():
                    break
                self._set(state="reconnecting", last_error="stream interrupted; reconnecting")
                self._bump_reconnects()
                self._wait(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX_SECONDS)
        except Exception as exc:  # unexpected: record and stop cleanly
            log.exception("camera worker %s failed", self.camera_id)
            self._set(state="error", last_error=f"worker failed: {exc}")
        finally:
            self._set(state="stopped")

    def _bump_reconnects(self) -> None:
        with self._lock:
            self._status["reconnects"] = int(self._status["reconnects"]) + 1

    def _wait(self, seconds: float) -> None:
        self._stop_event.wait(seconds)

    def _stream(self, capture: cv2.VideoCapture) -> None:
        now = _iso_now()
        self._set(state="streaming", connected_at=now, last_error=None)
        if self.detector is not None:
            self.detector.reset_tracking()  # a new stream is a new scene: old IDs must not carry over
        failures = 0
        index = 0
        last_persist = 0.0
        while not self._stop_event.is_set():
            if self._rule_reload.is_set():
                self._rule_reload.clear()
                self.pipeline.reload()
                self._set(rule_count=self.pipeline.rule_count)
            ok, frame = capture.read()
            if not ok or frame is None:
                failures += 1
                if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    self._set(last_error="no frames received from the camera")
                    return
                continue
            failures = 0
            if self._pace_interval is not None:
                time.sleep(self._pace_interval)
            index += 1
            with self._lock:
                self._status["frames_read"] = int(self._status["frames_read"]) + 1
                self._status["last_frame_at"] = _iso_now()
            self._frame_times.append(time.monotonic())
            if index % self.inference_stride != 0:
                continue
            last_persist = self._process(frame, last_persist)

    def _process(self, frame: np.ndarray, last_persist: float) -> float:
        if self.detector is None:
            self._publish_frame(frame, [], None)
            return last_persist
        started = time.perf_counter()
        try:
            result = self.detector.infer(frame, camera_id=self.camera_id, track=True)
        except RuntimeError as exc:
            # Report the real failure. Do not pretend the frame had no people.
            self._set(last_error=f"inference failed: {exc}", people_count=None)
            return last_persist
        latency_ms = (time.perf_counter() - started) * 1000.0
        detections = list(result.detections)
        tracks = [TrackObservation(d.track_id, tuple(d.bbox), d.confidence)
                  for d in detections if d.track_id is not None]
        fps = self._current_fps()
        with self._lock:
            self._status["frames_processed"] = int(self._status["frames_processed"]) + 1
            self._status["people_count"] = result.person_count
            self._status["latency_ms"] = round(latency_ms, 1)
            self._status["fps"] = fps
        now_mono = time.monotonic()
        if detections and now_mono - last_persist >= PERSIST_INTERVAL_SECONDS:
            payload = [{"class_name": d.class_name, "track_id": d.track_id,
                        "confidence": float(d.confidence), "bbox": [float(v) for v in d.bbox]}
                       for d in detections]
            try:
                self.store.record_detections(self.camera_id, _iso_now(), payload)
            except Exception as exc:  # database trouble must not stop capture
                self._set(last_error=f"could not store detections: {exc}")
            last_persist = now_mono
        annotated = annotate(frame, detections, result.person_count)

        try:
            female_safety_res = self.female_safety_analyzer.analyze(
                detections,
                frame_shape=frame.shape[:2],
                optical_flow_score=getattr(result, "violence_probability", 0.0),
            )
            result.female_safety = female_safety_res
        except Exception as exc:
            log.warning("Female safety analysis error: %s", exc)
            female_safety_res = None

        try:
            created = self.pipeline.process(annotated, tracks, timestamp=now_mono, observed_at=_iso_now(),
                                            inference_result=result)
            if created:
                log.info("camera %s created %d incident(s)", self.camera_id, len(created))
        except PipelineError as exc:
            self._set(last_error=f"event pipeline: {exc}")
        self._publish_frame(annotated, detections, result.person_count)

        try:
            from risk_engine import RiskFeatures
            feat = RiskFeatures.from_cv_result(result)
            risk_assessment = self.pipeline.risk_engine.classify(feat)
        except Exception:
            risk_assessment = None

        cam_name = getattr(self, "camera_name", None) or self.camera_id
        det_data: dict[str, Any] = {
            "camera_id": self.camera_id, "camera_name": cam_name, "people_count": result.person_count,
            "fps": fps, "latency_ms": round(latency_ms, 1),
            "tracks": [{"track_id": d.track_id, "confidence": round(float(d.confidence), 3),
                        "bbox": [round(float(v), 1) for v in d.bbox]} for d in detections],
        }
        if risk_assessment:
            det_data["risk_assessment"] = risk_assessment
        if female_safety_res:
            det_data["female_safety"] = female_safety_res.to_dict()

        self.on_event({"type": "detections", "data": det_data})
        self.on_event({
            "type": "detection",
            "channel": "detections",
            "camera_id": self.camera_id,
            "payload": {
                "id": f"det_{int(time.time() * 1000)}_{self.camera_id[:8]}",
                "camera_id": self.camera_id,
                "camera_name": cam_name,
                "people_count": result.person_count,
                "fps": fps,
                "latency_ms": round(latency_ms, 1),
                "risk_assessment": risk_assessment,
                "female_safety": female_safety_res.to_dict() if female_safety_res else None,
                "timestamp": _iso_now(),
                "tracks": [
                    {
                        "track_id": d.track_id,
                        "confidence": round(float(d.confidence), 3),
                        "bbox": [round(float(v), 1) for v in d.bbox],
                        "bbox_normalized": getattr(d, "bbox_normalized", None),
                    }
                    for d in detections
                ],
            },
            "timestamp": _iso_now(),
        })
        return last_persist

    def _publish_frame(self, annotated: np.ndarray, detections: list, people: int | None) -> None:
        now = time.monotonic()
        if now - self._latest_jpeg_at < LIVE_FRAME_INTERVAL_SECONDS:
            return
        try:
            jpeg = encode_jpeg(annotated, quality=75)
        except PipelineError:
            return
        with self._lock:
            self._latest_jpeg = jpeg
            self._latest_jpeg_at = now
        b64 = base64.b64encode(jpeg).decode("ascii")
        self.on_event({"type": "frame", "data": {
            "camera_id": self.camera_id,
            "jpeg_base64": b64,
            "people_count": people,
        }})
        self.on_event({
            "type": "feed_frame",
            "channel": "feed_frame",
            "camera_id": self.camera_id,
            "payload": {
                "camera_id": self.camera_id,
                "frame_number": self._status["frames_read"],
                "timestamp": _iso_now(),
                "active_detections_count": len(detections) if detections is not None else 0,
                "preview_base64": b64,
                "jpeg_base64": b64,
            },
            "timestamp": _iso_now(),
        })

    def _current_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return round((len(self._frame_times) - 1) / span, 1) if span > 0 else 0.0


class CameraManager:
    """Owns one worker per camera. Thread-safe. Start/stop/restart are idempotent."""

    def __init__(self, store, detector_factory: Callable[[], Any] | None, on_event: Callable[[dict], None],
                 *, inference_stride: int = 1) -> None:
        self.store = store
        self.detector_factory = detector_factory
        self.on_event = on_event
        self.inference_stride = inference_stride
        self._workers: dict[str, CameraWorker] = {}
        self._lock = threading.Lock()

    def start(self, camera_id: str) -> dict:
        cam_meta = self.store.get_camera(camera_id)  # NotFound if absent
        cam_name = cam_meta.get("name") if isinstance(cam_meta, dict) else camera_id
        with self._lock:
            existing = self._workers.get(camera_id)
            if existing is not None and existing.is_alive():
                return existing.status()
            source = source_from_text(self.store.camera_source(camera_id))
            detector = self.detector_factory() if self.detector_factory is not None else None
            worker = CameraWorker(camera_id=camera_id, source=source, store=self.store, detector=detector,
                                  on_event=self.on_event, inference_stride=self.inference_stride,
                                  name=cam_name)
            self._workers[camera_id] = worker
            worker.start()
            return worker.status()

    def stop(self, camera_id: str, timeout: float = 15.0) -> dict:
        self.store.get_camera(camera_id)
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker is None:
            return {"camera_id": camera_id, "state": "stopped", "inference_enabled": False}
        worker.stop()
        worker.join(timeout)
        if worker.is_alive():
            raise RuntimeError("camera worker did not stop within the timeout")
        return worker.status()

    def restart(self, camera_id: str) -> dict:
        self.stop(camera_id)
        return self.start(camera_id)

    def status(self, camera_id: str) -> dict:
        self.store.get_camera(camera_id)
        with self._lock:
            worker = self._workers.get(camera_id)
        if worker is None:
            return {"camera_id": camera_id, "state": "stopped", "inference_enabled": False}
        return worker.status()

    def all_status(self) -> list[dict]:
        with self._lock:
            workers = list(self._workers.values())
        return [w.status() for w in workers if w.is_alive()]

    def running_ids(self) -> list[str]:
        with self._lock:
            return [cid for cid, w in self._workers.items() if w.is_alive()]

    def latest_jpeg(self, camera_id: str) -> bytes | None:
        with self._lock:
            worker = self._workers.get(camera_id)
        if worker is not None:
            return worker.latest_jpeg()
        return None

    def get_worker(self, camera_id: str) -> CameraWorker | None:
        with self._lock:
            return self._workers.get(camera_id)

    def reload_rules(self, camera_id: str) -> None:
        with self._lock:
            worker = self._workers.get(camera_id)
        if worker is not None:
            worker.request_rule_reload()

    def shutdown(self, timeout: float = 15.0) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.stop()
        for worker in workers:
            worker.join(timeout)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()
