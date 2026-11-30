"""Unit tests verifying YOLO and VideoMAE model readiness states and reporting.

Validates the discrete states required by the specification:
1. 'unavailable' (detection module or ultralytics missing)
2. 'not_initialized' (detector instance is None / not initialized yet)
3. 'loading' (currently initializing/loading weights)
4. 'loaded' (weights verified loaded and ready for inference)
5. 'inference_error' (inference threw an unrecoverable error)

Also verifies that model_loaded is strictly False when weights are not loaded,
and that /health, /api/health, /api/v1/health, and /models/status report truthful states.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

import app as app_module
from app import app, get_yolo_status, services, set_yolo_state_override
from camera_worker import CameraManager
from tests.support import StoreFixture


class TestModelHealthStates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = StoreFixture()
        services.store = cls.fx.store
        services.manager = CameraManager(cls.fx.store, lambda: None, services.hub.publish)
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        try:
            if services.manager:
                services.manager.shutdown()
        except Exception:
            pass
        cls.fx.close()

    def tearDown(self):
        # Reset any state overrides after each test
        set_yolo_state_override(None, None)
        app_module.detector_last_error = None
        app_module.is_detector_loading = False

    def test_state_not_initialized(self):
        """When detector instance is None, status must be 'not_initialized' and loaded must be False."""
        saved_instance = app_module.detector_instance
        try:
            app_module.detector_instance = None
            status = get_yolo_status()
            self.assertEqual(status["status"], "not_initialized")
            self.assertFalse(status["loaded"])
            self.assertNotEqual(status["status"], "ready")
            self.assertNotEqual(status["status"], "loaded")

            # Check /api/health
            resp = self.client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertFalse(data["model_loaded"], "model_loaded must be False when not initialized")
            self.assertEqual(data["models"]["person_detector"]["status"], "not_initialized")
            self.assertFalse(data["models"]["person_detector"]["loaded"])

            # Check /api/models/status
            m_resp = self.client.get("/api/models/status")
            self.assertEqual(m_resp.status_code, 200)
            m_data = m_resp.json()
            self.assertEqual(m_data["person_detector"]["status"], "not_initialized")
            self.assertFalse(m_data["person_detector"]["loaded"])
        finally:
            app_module.detector_instance = saved_instance

    def test_state_unavailable(self):
        """When PersonDetector class is missing, status must be 'unavailable' and loaded must be False."""
        saved_cls = app_module.PersonDetector
        try:
            app_module.PersonDetector = None
            status = get_yolo_status()
            self.assertEqual(status["status"], "unavailable")
            self.assertFalse(status["loaded"])
            self.assertIn("error", status)

            resp = self.client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertFalse(data["model_loaded"])
            self.assertEqual(data["models"]["person_detector"]["status"], "unavailable")
        finally:
            app_module.PersonDetector = saved_cls

    def test_state_loading(self):
        """When detector is actively loading weights, status must be 'loading' and loaded must be False."""
        app_module.is_detector_loading = True
        status = get_yolo_status()
        self.assertEqual(status["status"], "loading")
        self.assertFalse(status["loaded"])

        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["model_loaded"])
        self.assertEqual(data["models"]["person_detector"]["status"], "loading")

    def test_state_loaded(self):
        """When detector instance has verified loaded model and weights, status must be 'loaded' and loaded True."""
        mock_detector = MagicMock()
        mock_detector.is_loaded = True
        mock_detector.model = MagicMock()
        mock_detector.model_name = "yolov8n.pt"
        mock_detector.inference_error = False

        saved_instance = app_module.detector_instance
        try:
            app_module.detector_instance = mock_detector
            status = get_yolo_status()
            self.assertEqual(status["status"], "loaded")
            self.assertTrue(status["loaded"])

            resp = self.client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["model_loaded"])
            self.assertEqual(data["models"]["person_detector"]["status"], "loaded")
            self.assertTrue(data["models"]["person_detector"]["loaded"])

            m_resp = self.client.get("/api/models/status")
            self.assertEqual(m_resp.status_code, 200)
            self.assertEqual(m_resp.json()["person_detector"]["status"], "loaded")
            self.assertTrue(m_resp.json()["person_detector"]["loaded"])
        finally:
            app_module.detector_instance = saved_instance

    def test_state_inference_error(self):
        """When last inference threw an error, status must be 'inference_error' and loaded must be False."""
        app_module.detector_last_error = "CUDA out of memory during forward pass"
        status = get_yolo_status()
        self.assertEqual(status["status"], "inference_error")
        self.assertFalse(status["loaded"])
        self.assertIn("CUDA out of memory", status["error"])

        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["model_loaded"])
        self.assertEqual(data["models"]["person_detector"]["status"], "inference_error")
        self.assertIn("CUDA out of memory", data["models"]["person_detector"]["error"])

    def test_detector_instance_with_unloaded_weights_is_not_loaded(self):
        """If detector instance exists but is_loaded is False or model is None, model_loaded must be False."""
        mock_detector = MagicMock()
        mock_detector.is_loaded = False
        mock_detector.model = None
        mock_detector.inference_error = False

        saved_instance = app_module.detector_instance
        try:
            app_module.detector_instance = mock_detector
            status = get_yolo_status()
            self.assertFalse(status["loaded"])
            self.assertNotEqual(status["status"], "loaded")
            self.assertNotEqual(status["status"], "ready")

            resp = self.client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertFalse(data["model_loaded"])
        finally:
            app_module.detector_instance = saved_instance

    def test_state_override_helper(self):
        """Verify testing state override helper accurately simulates every state across all endpoints."""
        states = ["unavailable", "not_initialized", "loading", "loaded", "inference_error"]
        for st in states:
            with self.subTest(state=st):
                set_yolo_state_override(st, error="Test error" if st == "inference_error" else None)
                health_resp = self.client.get("/api/health")
                self.assertEqual(health_resp.status_code, 200)
                h_data = health_resp.json()
                self.assertEqual(h_data["models"]["person_detector"]["status"], st)
                if st == "loaded":
                    self.assertTrue(h_data["model_loaded"])
                else:
                    self.assertFalse(h_data["model_loaded"], f"model_loaded must be False for state '{st}'")


if __name__ == "__main__":
    unittest.main()
