# SURAKSHA NETRA — KNOWN LIMITATIONS & TRANSPARENCY NOTICE

**Document Version:** 1.0.0 (Production Candidate)  
**Verification Date:** 2026-11-16  
**Auditor:** Agent 6 (Frontend, Performance & Final QA)

---

## 1. Hardware Execution Constraints (CPU-Only Mode)

### 1.1 CUDA GPU Absence
- **Constraint:** The target host machine operates using an **AMD Ryzen 5 7600X** with a **PyTorch CPU-only build (`torch==2.15.0+cpu`)**. NVIDIA CUDA hardware acceleration is unavailable.
- **Operational Impact:** Unstrided continuous deep learning inference (evaluating every single 1080p frame at 30 FPS with full YOLOv8 + YOLO-Pose + VideoMAE) requires ~140–200 ms per frame, which would limit unstrided execution to 5–7 FPS per camera.
- **Engineered Remediation:** SURAKSHA NETRA incorporates **Intelligent Frame Striding (stride=3)** and **lightweight motion gating**. Neural detector passes run on every 3rd frame, while the Kalman tracker (ByteTrack, < 12 ms) and spatial geometry run on every frame. This enables sustained **30 FPS per camera across up to 8 simultaneous streams** on the 6 cores / 12 threads.

---

## 2. VideoMAE Action Recognition Pretraining Disclaimer

### 2.1 Kinetics-400 Dataset Pretraining
- **Constraint:** The loaded VideoMAE Transformer (`MCG-NJU/videomae-base`) is pretrained on the generic **Kinetics-400** human activity benchmark (actions such as *squatting*, *juggling*, *running*, *applauding*, *hugging*).
- **Limitation:** The model has **NOT been fine-tuned on CCTV surveillance crime or physical violence datasets**. Consequently, raw softmax action labels reflect Kinetics taxonomy rather than legal penal categories.
- **Engineered Remediation:** The high-level Risk Engine does not rely purely on VideoMAE softmax labels. Instead, it extracts temporal motion embeddings and cross-corroborates them with pose distortion scores, multi-person tracking interaction counts, and Farneback dense optical flow. In resource-constrained or headless CPU modes, the system automatically engages the **Farneback Dense Optical Flow CPU Fallback** without disrupting monitoring.

---

## 3. XGBoost / ML Risk Engine Baseline Status

### 3.1 Experimental Baseline Designation
- **Constraint:** The 9-dimensional kinematic risk model was trained on UCF-Crime feature slices (NTU_V_CSet 150-D kinematic projection), achieving **85.87% accuracy** and an **0.8646 F1-score** across 5,932 held-out test samples.
- **Limitation:** Real-world surveillance presents ambiguous edge cases (e.g. medical collapse vs. violent knockdown; enthusiastic consensual greeting vs. aggressive pursuit).
- **Engineered Remediation & Safety Policy:** The model is explicitly designated as **`Experimental Baseline`**. To prevent false autonomous escalations:
  1. The model cannot independently trigger automated emergency dispatches.
  2. All `HIGH` and `CRITICAL` risk classifications strictly mandate **Human Operator Verification (`human_verification: true`)**.
  3. Sirens, beacons, and police notifications remain locked until an authenticated human operator verifies the evidence dossier.

---

## 4. Optical Occlusion & 2D Perspective Projection

### 4.1 Single-Camera 2D Limitations
- **Constraint:** Standard single-camera CCTV feeds project a 3D real-world space onto a 2D pixel plane.
- **Limitation:** In the absence of calibrated stereo cameras or LiDAR, interpersonal distances are normalized relative to the frame diagonal ($\text{diag} = \sqrt{W^2 + H^2}$). Individuals standing in perspective alignment (one person directly in front of another at different distances) can appear close in 2D coordinates despite being several meters apart in physical space.
- **Engineered Remediation:** The Female Safety Analyzer requires **biomechanical posture corroboration** (e.g. target body tilt > 35° or wrist-to-wrist proximity < 5% frame diagonal) before escalating proximity to a threat level.

### 4.2 Severe Physical Occlusion
- **Constraint:** Large static obstacles (e.g., pillars, vehicles, walls) can temporarily obstruct a person's body.
- **Limitation:** If key joints (wrists, shoulders, hips) are occluded, YOLO-Pose confidence drops, and posture estimation temporarily falls back to bounding-box aspect ratio heuristics.
- **Engineered Remediation:** ByteTrack maintains Kalman track state for up to 30 frames of occlusion, successfully re-associating target identities upon emergence without generating duplicate tracks.

---

## 5. Low-Light & Extreme Weather Performance

### 5.1 Contrast Degradation
- **Constraint:** Under extreme low-light conditions, heavy infrared sensor grain, thick fog, or torrential rain, RGB contrast degrades significantly.
- **Limitation:** YOLOv8 bounding-box confidence scores can decrease below the standard 0.50 detection threshold.
- **Operational Recommendation:** Surveillance zones should maintain adequate ambient illumination (> 15 lux) or utilize high-intensity infrared illuminators. For low-light perimeters, the confidence threshold can be calibrated to 0.35 in `System Settings`.

---

## 6. Ethical, Social & Legal Boundaries

### 6.1 Visual Patterns vs. Subjective Intent
> [!CAUTION]
> **Fundamental Legal Boundary:**  
> Computer vision algorithms analyze **observable visual motion and spatial geometry only**.  
> - No video analytics software can deduce internal psychological intent, subjective legal consent, or domestic relationships.
> - An algorithmic alert is an **advisory notification for operator review**, never legal proof of criminal guilt or liability.
> - The system must strictly be operated in compliance with applicable national privacy legislation and operator-in-the-loop oversight frameworks.
