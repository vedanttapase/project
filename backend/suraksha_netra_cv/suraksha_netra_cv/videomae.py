"""
VideoMAE and Temporal Action Recognition for Suraksha Netra CV.
Provides sliding window frame buffering, VideoMAE model integration,
and a high-performance optical flow / motion dynamics fallback engine.

Architecture & Validation Notice:
- Dependencies: 'transformers' and 'torch' are optional dependencies for deep learning inference.
  When absent or unloaded, the engine gracefully executes native Farneback Optical Flow.
- Weight Downloading: Automatic remote download of weights from HuggingFace is disabled by default
  to prevent unbounded network downloads. Gated behind ENABLE_VIDEOMAE_DOWNLOAD=true; otherwise
  relies on pre-cached local weights.
- Empirical Classification Notice: Pretrained 'MCG-NJU/videomae-base' is pre-trained on generic
  video (Kinetics-400) and is NOT fine-tuned on surveillance crime/violence datasets (such as UCF-Crime).
  Action scores represent motion anomaly heuristics and must not be presented as certified ground-truth violence.
"""

from __future__ import annotations

import logging
import collections
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import cv2

logger = logging.getLogger(__name__)


@dataclass
class ActionRecognitionResult:
    """Action and violence inference output for temporal window."""
    violence_probability: float
    action_label: str
    confidence: float
    motion_intensity: float = 0.0
    motion_entropy: float = 0.0
    is_violence: bool = False
    method: str = "Farneback Optical Flow"  # 'transformer' or 'Farneback Optical Flow'
    mode: str = "optical_flow_fallback"     # 'videomae_transformer' or 'optical_flow_fallback'
    latency_ms: float = 0.0
    inference_status: Optional[Dict[str, str]] = None
    embeddings: Optional[np.ndarray] = None

    @property
    def action_confidence(self) -> float:
        return self.confidence

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "violence_probability": round(float(self.violence_probability), 4),
            "action_label": str(self.action_label),
            "confidence": round(float(self.confidence), 4),
            "motion_intensity": round(float(self.motion_intensity), 3),
            "motion_entropy": round(float(self.motion_entropy), 3),
            "is_violence": bool(self.is_violence),
            "method": str(self.method),
            "mode": str(self.mode),
            "latency_ms": round(float(self.latency_ms), 2),
        }
        if self.inference_status is not None:
            d["inference_status"] = dict(self.inference_status)
        if self.embeddings is not None:
            d["embeddings_dim"] = int(self.embeddings.shape[-1])
        return d


class ActionRecognizer:
    """
    Temporal action and violence recognition engine.
    Maintains a sliding window of recent video frames (default 16 frames)
    and executes VideoMAE deep learning model or robust optical flow motion dynamics.
    """

    VIOLENCE_ACTIONS = {
        "fighting_violence",
        "punching",
        "slapping",
        "wrestling",
        "kicking",
        "assault",
        "abrupt_fight",
        "violence",
        "label_1",
    }

    def __init__(
        self,
        model_name: str = "MCG-NJU/videomae-base",
        window_size: int = 16,
        stride: int = 4,
        violence_threshold: float = 0.50,
        device: str = "cpu",
        use_deep_learning: bool = True,
    ):
        self.model_name = model_name
        self.actual_model_name = model_name
        self.window_size = max(4, int(window_size))
        self.stride = max(1, int(stride))
        self.violence_threshold = violence_threshold
        self.device = device
        self.use_deep_learning = use_deep_learning

        self.buffer: collections.deque = collections.deque(maxlen=self.window_size)
        self.frame_count = 0
        self.last_result: Optional[ActionRecognitionResult] = None

        self.model = None
        self.processor = None
        self.is_dl_loaded = False

        if self.use_deep_learning:
            self._load_dl_model()

    def _load_dl_model(self):
        """Attempt to load VideoMAE architecture via Transformers and PyTorch."""
        import os
        enable_download = os.getenv("ENABLE_VIDEOMAE_DOWNLOAD", "false").strip().lower() in {"1", "true", "yes"}

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForVideoClassification

            # Support pre-cached fine-tuned kinetics model or specified model
            candidates = [self.model_name]
            if self.model_name == "MCG-NJU/videomae-base":
                candidates = ["MCG-NJU/videomae-base-finetuned-kinetics", "MCG-NJU/videomae-base"]

            loaded = False
            last_err = None
            for cand in candidates:
                try:
                    self.processor = AutoImageProcessor.from_pretrained(
                        cand,
                        local_files_only=not enable_download,
                    )
                    self.model = AutoModelForVideoClassification.from_pretrained(
                        cand,
                        local_files_only=not enable_download,
                    )
                    self.actual_model_name = cand
                    loaded = True
                    break
                except Exception as cache_err:
                    last_err = cache_err
                    continue

            if not loaded:
                if not enable_download:
                    logger.info(
                        f"VideoMAE model '{self.model_name}' not found in local cache and "
                        f"ENABLE_VIDEOMAE_DOWNLOAD=false ({last_err}). Operating with Farneback optical flow fallback."
                    )
                    self.is_dl_loaded = False
                    self.model = None
                    self.processor = None
                    return
                # Download enabled:
                self.processor = AutoImageProcessor.from_pretrained(self.model_name)
                self.model = AutoModelForVideoClassification.from_pretrained(self.model_name)
                self.actual_model_name = self.model_name

            self.model.to(self.device)
            self.model.eval()
            self.is_dl_loaded = True
            logger.info(f"Loaded VideoMAE model '{self.actual_model_name}' on {self.device}")
        except Exception as e:
            self.is_dl_loaded = False
            self.model = None
            self.processor = None
            logger.info(
                f"VideoMAE deep learning weights/libraries unavailable ({e}). "
                f"Active mode: Farneback optical flow & motion-dynamics engine."
            )

    def get_status(self) -> Dict[str, str]:
        """
        Expose actual inference status:
        {"model": "VideoMAE", "status": "loaded", "inference_mode": "transformer", "mode": "videomae_transformer", ...}
        when Transformer weights/libraries are operational,
        and {"model": "VideoMAE", "status": "unavailable", "fallback": "Farneback Optical Flow", "inference_mode": "optical_flow", "mode": "optical_flow_fallback", ...}
        when using optical flow fallback.
        Never claim Transformer is running when falling back to optical flow.
        """
        if self.is_dl_loaded and self.model is not None and self.processor is not None:
            return {
                "model": "VideoMAE",
                "status": "loaded",
                "inference_mode": "transformer",
                "mode": "videomae_transformer",
                "model_name": self.actual_model_name,
                "domain_notice": (
                    "Kinetics-400 pretrained VideoMAE detects general human actions; "
                    "physical violence requires multi-person corroboration."
                ),
            }
        return {
            "model": "VideoMAE",
            "status": "unavailable",
            "fallback": "Farneback Optical Flow",
            "inference_mode": "optical_flow",
            "mode": "optical_flow_fallback",
            "domain_notice": (
                "Optical flow motion dynamics active. Cannot declare physical violence independently."
            ),
        }

    @property
    def status(self) -> Dict[str, str]:
        """Expose actual inference status as property."""
        return self.get_status()

    def reset(self):
        """Reset internal frame buffer and state."""
        self.buffer.clear()
        self.frame_count = 0
        self.last_result = None

    def push_frame(self, frame: np.ndarray) -> bool:
        """
        Push incoming frame into sliding window buffer.

        Returns:
            True if buffer is full and ready for prediction, False otherwise.
        """
        self.frame_count += 1
        self.buffer.append(frame)
        return len(self.buffer) >= self.window_size

    def predict(
        self, frames: Optional[List[np.ndarray]] = None
    ) -> ActionRecognitionResult:
        """
        Run temporal action and violence recognition.

        Args:
            frames: Optional explicit list of frames (e.g. 16 frames).
                    If None, uses current sliding window buffer.

        Returns:
            ActionRecognitionResult with violence_probability, label, and metrics.
        """
        import time
        start_time = time.perf_counter()
        target_frames = list(frames) if frames is not None else list(self.buffer)

        if not target_frames:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return ActionRecognitionResult(
                violence_probability=0.0,
                action_label="no_frames",
                confidence=1.0,
                method="empty",
                mode="optical_flow_fallback",
                latency_ms=latency_ms,
                inference_status=self.get_status(),
            )

        if len(target_frames) < 2:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return ActionRecognitionResult(
                violence_probability=0.0,
                action_label="normal",
                confidence=0.8,
                method="insufficient_frames",
                mode="optical_flow_fallback",
                latency_ms=latency_ms,
                inference_status=self.get_status(),
            )

        # 1. Try Deep Learning VideoMAE if available
        if self.is_dl_loaded and self.model is not None and self.processor is not None:
            try:
                res = self._predict_videomae(target_frames)
                res.latency_ms = (time.perf_counter() - start_time) * 1000.0
                self.last_result = res
                return res
            except Exception as e:
                logger.warning(f"VideoMAE inference failed: {e}. Falling back to optical flow.")

        # 2. Optical Flow & Motion Dynamics Fallback
        res = self._predict_motion_dynamics(target_frames)
        res.latency_ms = (time.perf_counter() - start_time) * 1000.0
        self.last_result = res
        return res

    predict_window = predict

    def preprocess_frames(
        self, frames: List[np.ndarray], target_shape: Tuple[int, int] = (224, 224)
    ) -> List[np.ndarray]:
        """
        Preprocess video frames for 16-frame VideoMAE clip input.
        - Uniformly samples/interpolates exactly window_size (16) frames.
        - Converts BGR, BGRA, or grayscale to 3-channel RGB.
        - Resizes to target_shape (width, height) = (224, 224).
        - Enforces contiguous uint8 arrays.
        """
        if not frames:
            return []

        # Uniform temporal sampling to window_size (default 16 frames)
        if len(frames) == self.window_size:
            sampled = list(frames)
        else:
            indices = np.linspace(0, len(frames) - 1, self.window_size).astype(int)
            sampled = [frames[i] for i in indices]

        tw, th = target_shape
        rgb_frames = []
        for f in sampled:
            if f is None or not isinstance(f, np.ndarray) or f.size == 0:
                rgb_frames.append(np.zeros((th, tw, 3), dtype=np.uint8))
                continue

            # Ensure uint8
            if f.dtype != np.uint8:
                f = np.clip(f, 0, 255).astype(np.uint8)

            # Convert to 3-channel RGB
            if f.ndim == 2:
                rgb = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB)
            elif f.ndim == 3:
                channels = f.shape[2]
                if channels == 3:
                    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                elif channels == 4:
                    rgb = cv2.cvtColor(f, cv2.COLOR_BGRA2RGB)
                elif channels == 1:
                    rgb = cv2.cvtColor(f.squeeze(axis=2), cv2.COLOR_GRAY2RGB)
                else:
                    rgb = cv2.cvtColor(f[:, :, :3], cv2.COLOR_BGR2RGB)
            else:
                rgb = np.zeros((th, tw, 3), dtype=np.uint8)

            # Resize if dimensions differ
            cur_h, cur_w = rgb.shape[:2]
            if cur_w != tw or cur_h != th:
                rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)

            rgb_frames.append(np.ascontiguousarray(rgb))

        return rgb_frames

    def extract_embeddings(
        self, frames: Optional[List[np.ndarray]] = None
    ) -> Optional[np.ndarray]:
        """
        Extract spatiotemporal feature embeddings (768-dim) from VideoMAE transformer.
        Represents multi-frame sequence dynamics via mean-pooled ViT tubelet tokens.

        Args:
            frames: Optional list of video frames. If None, uses internal buffer.

        Returns:
            np.ndarray of shape (768,) representing the 16-frame spatiotemporal clip,
            or None if deep learning model is unavailable.
        """
        if not self.is_dl_loaded or self.model is None or self.processor is None:
            return None

        target_frames = list(frames) if frames is not None else list(self.buffer)
        if not target_frames:
            return None

        import torch

        rgb_frames = self.preprocess_frames(target_frames, target_shape=(224, 224))
        inputs = self.processor(list(rgb_frames), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            if hasattr(outputs, "hidden_states") and outputs.hidden_states:
                last_hidden = outputs.hidden_states[-1]
                embedding = last_hidden.mean(dim=1).squeeze(0).cpu().numpy()
            elif hasattr(self.model, "videomae"):
                vmae_out = self.model.videomae(**inputs)
                embedding = vmae_out.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy()
            elif hasattr(outputs, "logits"):
                embedding = outputs.logits.squeeze(0).cpu().numpy()
            else:
                return None

        return embedding.astype(np.float32)

    def _predict_videomae(
        self, frames: List[np.ndarray]
    ) -> ActionRecognitionResult:
        """Run VideoMAE deep learning forward pass."""
        import torch

        rgb_frames = self.preprocess_frames(frames, target_shape=(224, 224))
        inputs = self.processor(list(rgb_frames), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        embeddings = None
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            if hasattr(outputs, "hidden_states") and outputs.hidden_states:
                last_hidden = outputs.hidden_states[-1]
                embeddings = last_hidden.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        id2label = getattr(self.model.config, "id2label", None) or {}
        raw_label = id2label.get(top_idx, f"action_{top_idx}").lower()

        motion_res = self._predict_motion_dynamics(frames)

        # Handle binary classification (LABEL_0 = normal, LABEL_1 = violence) or fine-tuned categories
        if raw_label in ("label_0", "label_1"):
            # Check for un-fine-tuned base models: base models like MCG-NJU/videomae-base
            # have a randomly initialized classifier head that emits arbitrary uncalibrated logits.
            # Corroborate with optical flow motion dynamics to prevent false positives when stationary.
            if motion_res.violence_probability < 0.20:
                violence_prob = motion_res.violence_probability
                label = motion_res.action_label
            else:
                label = "violence" if top_idx == 1 else "normal"
                violence_prob = float(probs[1]) if len(probs) > 1 else (1.0 if top_idx == 1 else 0.0)
        else:
            # Multi-class fine-tuned model (e.g. Kinetics-400)
            label = raw_label
            violence_prob = 0.0
            for idx, p in enumerate(probs):
                class_name = id2label.get(idx, "").lower()
                if any(term in class_name for term in ["fight", "punch", "slap", "wrestl", "kick", "hit", "assault", "violence", "abuse"]):
                    violence_prob += float(p)

            # Kinetics-400 notice: Kinetics-400 contains general human actions (e.g. wrestling, punching bag).
            # True surveillance violence requires corroboration with motion dynamics.
            if violence_prob >= 0.50 and motion_res.motion_intensity < 1.0:
                violence_prob = min(0.30, violence_prob)

        violence_prob = min(1.0, max(0.0, violence_prob))
        is_violence = violence_prob >= self.violence_threshold or label in self.VIOLENCE_ACTIONS
        if is_violence and motion_res.motion_intensity < 0.6:
            is_violence = False
            violence_prob = min(0.20, violence_prob)

        return ActionRecognitionResult(
            violence_probability=violence_prob,
            action_label=label,
            confidence=confidence,
            motion_intensity=motion_res.motion_intensity,
            motion_entropy=motion_res.motion_entropy,
            is_violence=is_violence,
            method="transformer",
            mode="videomae_transformer",
            inference_status=self.get_status(),
            embeddings=embeddings,
        )

    def _predict_motion_dynamics(
        self, frames: List[np.ndarray]
    ) -> ActionRecognitionResult:
        """
        High-fidelity motion dynamics analysis via Farneback optical flow and frame differencing.
        Computes motion magnitude, directional entropy, and burstiness to detect violent actions.
        """
        import cv2

        # Downscale frames for fast processing (e.g. max dimension 160)
        gray_frames = []
        target_h, target_w = None, None
        for f in frames:
            if f is None or not isinstance(f, np.ndarray) or f.size == 0:
                continue
            if f.ndim == 3 and f.shape[2] == 4:
                gray = cv2.cvtColor(f, cv2.COLOR_BGRA2GRAY)
            elif f.ndim == 3 and f.shape[2] == 3:
                gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            elif f.ndim == 3 and f.shape[2] == 1:
                gray = f[:, :, 0]
            elif f.ndim == 2:
                gray = f.copy()
            else:
                continue

            if not gray.flags['C_CONTIGUOUS']:
                gray = np.ascontiguousarray(gray)
            if gray.dtype != np.uint8:
                gray = np.clip(gray, 0, 255).astype(np.uint8)

            gh, gw = gray.shape[:2]
            if target_h is None:
                scale = min(1.0, 160.0 / max(gh, gw))
                target_w = max(16, int(gw * scale))
                target_h = max(16, int(gh * scale))

            if (gw, gh) != (target_w, target_h):
                gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)

            gray_frames.append(gray)

        magnitudes = []
        angles = []
        accelerations = []
        coverages = []
        prev_mag = None

        for t in range(len(gray_frames) - 1):
            prev = gray_frames[t]
            curr = gray_frames[t + 1]

            # Farneback Optical Flow
            flow = cv2.calcOpticalFlowFarneback(
                prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            fx, fy = flow[..., 0], flow[..., 1]
            mag, ang = cv2.cartToPolar(fx, fy, angleInDegrees=True)

            # Filter insignificant noise
            active_mask = mag > 0.8
            cov = float(np.count_nonzero(active_mask)) / float(mag.size)
            coverages.append(cov)

            if np.any(active_mask):
                mean_mag = float(np.mean(mag[active_mask]))
                active_angles = ang[active_mask]
            else:
                mean_mag = 0.0
                active_angles = np.array([])

            magnitudes.append(mean_mag)
            if len(active_angles) > 0:
                angles.extend(active_angles.tolist())

            # Acceleration (temporal burst between transitions)
            if prev_mag is not None:
                acc = abs(mean_mag - prev_mag)
                accelerations.append(acc)
            prev_mag = mean_mag

        avg_magnitude = float(np.mean(magnitudes)) if magnitudes else 0.0
        max_magnitude = float(np.max(magnitudes)) if magnitudes else 0.0
        avg_accel = float(np.mean(accelerations)) if accelerations else 0.0
        max_accel = float(np.max(accelerations)) if accelerations else 0.0
        avg_coverage = float(np.mean(coverages)) if coverages else 0.0

        # Calculate directional entropy (erratic motion has high entropy across all 360 deg)
        entropy = 0.0
        if len(angles) >= 10:
            hist, _ = np.histogram(angles, bins=8, range=(0, 360))
            probs = hist / np.sum(hist)
            probs = probs[probs > 0]
            entropy = float(-np.sum(probs * np.log2(probs)))  # Max entropy for 8 bins is 3.0

        # Heuristic Action & Motion Dynamics Decision Engine (Optical Flow Fallback)
        # Note: Uncorroborated single-stream optical flow on CPU cannot distinguish fights
        # from rapid hand gestures, object movement, or camera auto-exposure shifts.
        # Therefore, violence_probability is strictly capped (<= 0.34), labels avoid
        # declaring fighting_violence, and is_violence is ALWAYS False.
        # Normal hand gestures, walking, or sitting must NEVER trigger high violence scores.
        if avg_magnitude < 0.6 and max_magnitude < 1.5:
            label = "stationary"
            violence_prob = 0.01
            confidence = 0.95
        elif avg_coverage < 0.08:
            # Localized movement (e.g. hand gestures, talking, typing, nodding)
            label = "hand_gesture" if avg_magnitude > 1.0 else "normal_activity"
            violence_prob = min(0.12, 0.02 + 0.03 * min(3.0, avg_magnitude))
            confidence = 0.88
        elif avg_magnitude < 2.5 and entropy < 2.0:
            label = "normal_walking"
            violence_prob = min(0.10, 0.03 + 0.03 * avg_magnitude)
            confidence = 0.88
        elif avg_magnitude >= 4.0 and entropy < 2.1:
            label = "running"
            violence_prob = 0.18
            confidence = 0.82
        elif (avg_magnitude > 2.0 or max_magnitude > 4.5) and entropy > 2.4 and max_accel > 1.8:
            # High chaotic motion with acceleration bursts (e.g. abrupt multi-directional motion)
            label = "abrupt_motion"
            m_factor = min(1.0, avg_magnitude / 6.0)
            e_factor = min(1.0, max(0.0, (entropy - 2.0) / 1.0))
            a_factor = min(1.0, max_accel / 4.0)
            raw_prob = 0.20 + 0.08 * m_factor + 0.04 * e_factor + 0.02 * a_factor
            violence_prob = min(0.34, max(0.20, raw_prob))
            confidence = 0.80
        elif max_accel > 3.0 or (avg_magnitude > 2.0 and entropy > 2.2):
            label = "rapid_movement"
            entropy_boost = max(0.0, (entropy - 1.8) * 0.05)
            violence_prob = min(0.28, 0.12 + 0.03 * max_accel + entropy_boost)
            confidence = 0.75
        else:
            label = "normal_activity"
            violence_prob = 0.08
            confidence = 0.80

        # In optical flow fallback, without multi-person spatial interaction or fine-tuned deep learning,
        # we never assert violence.
        is_violence = False

        return ActionRecognitionResult(
            violence_probability=violence_prob,
            action_label=label,
            confidence=confidence,
            motion_intensity=avg_magnitude,
            motion_entropy=entropy,
            is_violence=is_violence,
            method="Farneback Optical Flow",
            mode="optical_flow_fallback",
            inference_status=self.get_status(),
        )
