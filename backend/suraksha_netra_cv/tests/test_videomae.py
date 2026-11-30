"""
Unit tests for VideoMAE and Motion Dynamics Action Recognition.
"""

import unittest
from pathlib import Path
import sys
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent.parent))

from suraksha_netra_cv.videomae import (
    ActionRecognizer,
    ActionRecognitionResult,
)


class TestActionRecognition(unittest.TestCase):
    """Test sliding window buffering and optical flow motion recognition."""

    def setUp(self):
        self.recognizer = ActionRecognizer(
            window_size=8,
            use_deep_learning=False,  # Test optical flow / motion dynamics
        )

    def test_buffer_sliding_window(self):
        self.assertEqual(len(self.recognizer.buffer), 0)

        # Push 12 dummy frames
        for i in range(12):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            ready = self.recognizer.push_frame(frame)
            if i >= 7:
                self.assertTrue(ready)

        # Buffer should be capped at window_size=8
        self.assertEqual(len(self.recognizer.buffer), 8)

        self.recognizer.reset()
        self.assertEqual(len(self.recognizer.buffer), 0)

    def test_predict_empty_or_few_frames(self):
        res_empty = self.recognizer.predict([])
        self.assertEqual(res_empty.violence_probability, 0.0)

        res_single = self.recognizer.predict([np.zeros((100, 100, 3), dtype=np.uint8)])
        self.assertEqual(res_single.violence_probability, 0.0)

    def test_static_frames_motion_dynamics(self):
        # 8 completely static identical frames
        static_frames = [np.ones((120, 160, 3), dtype=np.uint8) * 128 for _ in range(8)]
        res = self.recognizer.predict(static_frames)

        self.assertEqual(res.action_label, "stationary")
        self.assertLess(res.violence_probability, 0.05)
        self.assertFalse(res.is_violence)

    def test_linear_motion_walking(self):
        # Translating square smoothly from left to right (smooth laminar flow)
        frames = []
        for step in range(8):
            f = np.zeros((120, 160, 3), dtype=np.uint8)
            x = 20 + step * 4
            cv2.rectangle(f, (x, 40), (x + 30, 80), (255, 255, 255), -1)
            frames.append(f)

        res = self.recognizer.predict(frames)
        self.assertIn(res.action_label, ["normal_walking", "normal_activity", "running", "abrupt_motion"])
        self.assertLess(res.violence_probability, 0.40)
        self.assertFalse(res.is_violence)

    def test_chaotic_motion_violence_detection(self):
        # Rapid, multi-directional high-contrast bursts (chaotic motion simulation)
        rng = np.random.RandomState(42)
        frames = []
        for i in range(8):
            f = np.zeros((120, 160, 3), dtype=np.uint8)
            # Draw multiple erratic patches jumping randomly
            for _ in range(5):
                rx = rng.randint(10, 130)
                ry = rng.randint(10, 90)
                cv2.circle(f, (rx, ry), 15, (255, 255, 255), -1)
            frames.append(f)

        res = self.recognizer.predict(frames)
        # Should have elevated directional entropy and higher violence probability (capped < 0.35 on optical flow)
        self.assertGreater(res.motion_entropy, 1.5)
        self.assertGreater(res.violence_probability, 0.20)
        self.assertLessEqual(res.violence_probability, 0.35)
        self.assertFalse(res.is_violence)
        self.assertIn(res.action_label, ["abrupt_motion", "rapid_movement"])

    def test_action_result_to_dict(self):
        res = ActionRecognitionResult(
            violence_probability=0.75,
            action_label="fighting_violence",
            confidence=0.88,
            motion_intensity=5.2,
            motion_entropy=2.6,
            is_violence=True,
            method="Farneback Optical Flow",
            mode="optical_flow_fallback",
            latency_ms=15.2,
            inference_status={"model": "VideoMAE", "status": "unavailable", "fallback": "Farneback Optical Flow"},
        )
        d = res.to_dict()
        self.assertEqual(d["action_label"], "fighting_violence")
        self.assertEqual(d["violence_probability"], 0.75)
        self.assertTrue(d["is_violence"])
        self.assertEqual(d["method"], "Farneback Optical Flow")
        self.assertEqual(d["mode"], "optical_flow_fallback")
        self.assertEqual(d["latency_ms"], 15.2)
        self.assertEqual(d["inference_status"]["fallback"], "Farneback Optical Flow")

    def test_videomae_base_default_model_name(self):
        # Default model name should be MCG-NJU/videomae-base
        rec = ActionRecognizer(use_deep_learning=False)
        self.assertEqual(rec.model_name, "MCG-NJU/videomae-base")

    def test_status_reporting_fallback(self):
        # When DL is disabled or unavailable, status must report Farneback Optical Flow fallback
        rec = ActionRecognizer(use_deep_learning=False)
        st = rec.get_status()
        self.assertEqual(st["model"], "VideoMAE")
        self.assertEqual(st["status"], "unavailable")
        self.assertEqual(st["fallback"], "Farneback Optical Flow")
        self.assertEqual(st["mode"], "optical_flow_fallback")
        self.assertEqual(rec.status, st)

        # Test prediction never claims transformer
        static_frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(8)]
        res = rec.predict(static_frames)
        self.assertNotEqual(res.method, "transformer")
        self.assertEqual(res.method, "Farneback Optical Flow")
        self.assertEqual(res.mode, "optical_flow_fallback")
        self.assertGreaterEqual(res.latency_ms, 0.0)
        self.assertEqual(res.inference_status, st)

    def test_status_reporting_transformer_when_loaded(self):
        # When DL is enabled with MCG-NJU/videomae-base
        rec = ActionRecognizer(model_name="MCG-NJU/videomae-base", use_deep_learning=True)
        if rec.is_dl_loaded:
            st = rec.get_status()
            self.assertEqual(st["model"], "VideoMAE")
            self.assertEqual(st["status"], "loaded")
            self.assertEqual(st["inference_mode"], "transformer")
            self.assertEqual(st["mode"], "videomae_transformer")
            self.assertEqual(rec.status, st)

            frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(16)]
            res = rec.predict(frames)
            self.assertEqual(res.method, "transformer")
            self.assertEqual(res.mode, "videomae_transformer")
            self.assertGreater(res.latency_ms, 0.0)
            self.assertEqual(res.inference_status, st)
        else:
            self.assertEqual(rec.get_status()["status"], "unavailable")
            self.assertEqual(rec.get_status()["fallback"], "Farneback Optical Flow")
            self.assertEqual(rec.get_status()["mode"], "optical_flow_fallback")

    def test_offline_videomae_loading_kinetics(self):
        """Verify offline loading from HuggingFace cache using MCG-NJU/videomae-base-finetuned-kinetics."""
        rec = ActionRecognizer(model_name="MCG-NJU/videomae-base-finetuned-kinetics", use_deep_learning=True)
        if rec.is_dl_loaded:
            self.assertTrue(rec.is_dl_loaded)
            self.assertIsNotNone(rec.model)
            self.assertIsNotNone(rec.processor)
            self.assertEqual(len(rec.model.config.id2label), 400)
            st = rec.get_status()
            self.assertEqual(st["status"], "loaded")
            self.assertEqual(st["inference_mode"], "transformer")
            self.assertEqual(st["mode"], "videomae_transformer")
        else:
            self.assertEqual(rec.get_status()["status"], "unavailable")

    def test_temporal_frame_preprocessing_16_frames(self):
        """Verify uniform sampling, channel normalization, and resizing for 16-frame clips."""
        rec = ActionRecognizer(window_size=16, use_deep_learning=False)

        # 1. Variable frame count (5 frames -> sampled to 16)
        raw_5 = [np.random.randint(0, 255, (100, 120, 3), dtype=np.uint8) for _ in range(5)]
        sampled_16 = rec.preprocess_frames(raw_5, target_shape=(224, 224))
        self.assertEqual(len(sampled_16), 16)
        for f in sampled_16:
            self.assertEqual(f.shape, (224, 224, 3))
            self.assertEqual(f.dtype, np.uint8)

        # 2. Variable frame count (30 frames -> sampled to 16)
        raw_30 = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(30)]
        sampled_30 = rec.preprocess_frames(raw_30, target_shape=(224, 224))
        self.assertEqual(len(sampled_30), 16)
        for f in sampled_30:
            self.assertEqual(f.shape, (224, 224, 3))

        # 3. Grayscale 2D input -> 3-channel RGB output
        gray_frames = [np.ones((80, 80), dtype=np.uint8) * 100 for _ in range(16)]
        rgb_out = rec.preprocess_frames(gray_frames, target_shape=(224, 224))
        self.assertEqual(len(rgb_out), 16)
        self.assertEqual(rgb_out[0].shape, (224, 224, 3))

        # 4. BGRA 4-channel input -> 3-channel RGB output
        bgra_frames = [np.zeros((120, 160, 4), dtype=np.uint8) for _ in range(16)]
        rgb_from_bgra = rec.preprocess_frames(bgra_frames, target_shape=(224, 224))
        self.assertEqual(len(rgb_from_bgra), 16)
        self.assertEqual(rgb_from_bgra[0].shape, (224, 224, 3))

    def test_optical_flow_robustness_mismatched_dimensions(self):
        """Enforce single-channel grayscale uint8 and identical dimensions for arbitrary inputs."""
        rec = ActionRecognizer(window_size=8, use_deep_learning=False)

        # Mismatched sizes, channels, and types
        irregular_frames = [
            np.zeros((240, 320, 3), dtype=np.uint8),
            np.ones((480, 640, 4), dtype=np.uint8) * 50,
            np.full((120, 160), 120, dtype=np.uint8),
            np.random.uniform(0, 255, (200, 200, 3)).astype(np.float32),
            np.ones((100, 100, 1), dtype=np.uint8) * 80,
            np.zeros((300, 400, 3), dtype=np.uint8),
            np.ones((240, 320, 3), dtype=np.uint8) * 150,
            np.zeros((240, 320, 3), dtype=np.uint8),
        ]

        # Must execute cleanly without OpenCV shape mismatch crash
        res = rec.predict(irregular_frames)
        self.assertEqual(res.method, "Farneback Optical Flow")
        self.assertLessEqual(res.violence_probability, 0.34)
        self.assertFalse(res.is_violence)

    def test_optical_flow_strict_ceiling_and_no_violence(self):
        """Verify optical flow motion probability is strictly capped at <= 0.34 and is_violence=False."""
        rec = ActionRecognizer(window_size=8, use_deep_learning=False)

        # Extreme random noise to trigger maximum conceivable optical flow motion & entropy
        rng = np.random.RandomState(999)
        extreme_frames = [rng.randint(0, 256, (120, 160, 3), dtype=np.uint8) for _ in range(8)]

        res = rec.predict(extreme_frames)
        self.assertEqual(res.method, "Farneback Optical Flow")
        self.assertLessEqual(res.violence_probability, 0.34)
        self.assertFalse(res.is_violence)

    def test_normal_activities_never_trigger_high_violence(self):
        """Verify normal hand gestures, walking, and sitting never trigger high violence scores."""
        rec = ActionRecognizer(window_size=8, use_deep_learning=False)

        # 1. Sitting / stationary
        sitting_frames = [np.full((120, 160, 3), 128, dtype=np.uint8) for _ in range(8)]
        res_sitting = rec.predict(sitting_frames)
        self.assertLessEqual(res_sitting.violence_probability, 0.05)
        self.assertFalse(res_sitting.is_violence)
        self.assertEqual(res_sitting.action_label, "stationary")

        # 2. Normal walking (translating rectangle)
        walking_frames = []
        for i in range(8):
            f = np.zeros((120, 160, 3), dtype=np.uint8)
            cv2.rectangle(f, (20 + i * 4, 30), (50 + i * 4, 90), (200, 200, 200), -1)
            walking_frames.append(f)
        res_walking = rec.predict(walking_frames)
        self.assertLessEqual(res_walking.violence_probability, 0.15)
        self.assertFalse(res_walking.is_violence)

        # 3. Hand gesture (small moving patch in corner, static background)
        gesture_frames = []
        for i in range(8):
            f = np.zeros((120, 160, 3), dtype=np.uint8)
            # Body static
            cv2.rectangle(f, (60, 40), (100, 110), (180, 180, 180), -1)
            # Hand gesturing up and down
            hy = 50 + int(10 * np.sin(i))
            cv2.circle(f, (110, hy), 8, (220, 220, 220), -1)
            gesture_frames.append(f)
        res_gesture = rec.predict(gesture_frames)
        self.assertLessEqual(res_gesture.violence_probability, 0.20)
        self.assertFalse(res_gesture.is_violence)

    def test_spatiotemporal_feature_embeddings(self):
        """Verify VideoMAE 768-dim temporal spatiotemporal feature embeddings extraction."""
        rec = ActionRecognizer(model_name="MCG-NJU/videomae-base-finetuned-kinetics", use_deep_learning=True)
        if rec.is_dl_loaded:
            frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(16)]
            embeddings = rec.extract_embeddings(frames)
            self.assertIsNotNone(embeddings)
            self.assertEqual(embeddings.shape, (768,))
            self.assertEqual(embeddings.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(embeddings)))
        else:
            # When DL disabled, extract_embeddings returns None
            rec_nodl = ActionRecognizer(use_deep_learning=False)
            self.assertIsNone(rec_nodl.extract_embeddings([np.zeros((100, 100, 3), dtype=np.uint8)]))


if __name__ == "__main__":
    unittest.main()
