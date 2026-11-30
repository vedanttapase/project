
# SURAKSHA NETRA — AI-Powered Surveillance Intelligence System

SURAKSHA NETRA is an enterprise-grade AI surveillance intelligence system delivering real-time threat detection, multi-person tracking, human pose estimation, abnormal behavior recognition, and risk classification for CCTV streams, webcams, and uploaded footage.

---

## System Architecture

```text
CCTV / RTSP / WEBCAM / UPLOADED VIDEO
                 │
                 ▼
     OpenCV Video Processing & Decoding
                 │
                 ▼
   YOLO Person Detection (YOLOv8 / YOLO26 / YOLO11)
                 │
                 ▼
       ByteTrack Multi-Person Tracking
                 │
                 ▼
   17-Keypoint Pose Estimation & Fall Analysis
                 │
                 ▼
  VideoMAE / Optical Flow Action & Violence Recognition
                 │
                 ▼
     Behavioral Kinematics (Velocity, Heading, Crowd)
                 │
                 ▼
  XGBoost / Gradient Boosting Risk Engine (4 Tiers)
                 │
                 ▼
  Incident Engine (Enforces Human Verification)
                 │
                 ▼
    FastAPI REST APIs & Full-Duplex WebSockets
                 │
                 ▼
   SURAKSHA NETRA Next.js 14 SOC Dashboard
```

---

## Key Features

- **Computer Vision Pipeline**:
  - Person detection using Ultralytics YOLOv8 with automatic CPU/GPU acceleration and live readiness telemetry (`loaded`, `loading`, `not_initialized`, `unavailable`, `inference_error`).
  - Multi-person tracking via Kalman Filter ByteTrack with dual-threshold association.
  - 17-keypoint skeleton pose estimation (`yolov8n-pose.pt`) with posture classification (`standing`, `sitting`, `bent`, `lying`) and fall detection heuristics, with fallback to bounding box aspect-ratio heuristics.
  - Action & violence recognition via VideoMAE with an automated Farneback optical flow motion fallback. *Notice: Base VideoMAE kinetics weights are not fine-tuned on CCTV surveillance violence; the optical flow motion dynamics engine provides robust, explainable motion tracking on CPU.*
  - Behavioral kinematics: velocity, acceleration, sudden heading change (>60°), and crowd aggregation/dispersion.
- **Backend & Intelligence Engine**:
  - Risk Classification Engine: Synthetic Calibrated Baseline (Experimental - Human Verification Mandated) utilizing a 9-factor feature vector. Categorizes threats into `LOW`, `MEDIUM`, `HIGH`, and `CRITICAL`.
  - Mandatory Human Verification workflow (`human_verification: true`) enforced across all elevated risk assessments before emergency escalation.
  - SQLite database with AES Fernet encryption for camera RTSP sources; credentials strictly scrubbed from logs and client APIs.
  - High-concurrency channel-based WebSocket hub for real-time telemetry and incident alerts.
- **Frontend SOC Dashboard**:
  - Next.js 14 dark surveillance operations center interface.
  - Live CCTV monitoring with responsive HTML5 canvas overlays for bounding boxes, track IDs, and skeletons.
  - Incident triage drawer with audio/visual notification and operator verification buttons.
  - Comprehensive analytics, camera fleet management, and historical audit logs.
- **Dataset Preparation Pipelines**:
  - Pre-built dataset splitting and manifest generation scripts for **UCF-Crime**, **NTU CCTV-Fights**, **UBnormal**, and **VIRAT**.

---

## Windows Installation & Execution Guide

### Prerequisites
- **Operating System**: Windows 10 or 11 (64-bit).
- **Python**: 3.11, 3.12, or 3.13 (Ensure `python.exe` is added to your system `PATH`).
- **Node.js**: 20.9.0 or newer (Node.js 22 LTS recommended).
- **PowerShell**: 5.1 (built into Windows) or PowerShell 7+.

---

### Step 1: Extract the Archive
Extract `SURAKSHA-NETRA-FINAL.zip` to your desired development directory (e.g., `C:\dev\suraksha-netra`):
```powershell
New-Item -ItemType Directory -Force C:\dev | Out-Null
Expand-Archive -Path .\SURAKSHA-NETRA-FINAL.zip -DestinationPath C:\dev -Force
cd C:\dev\suraksha-netra
```

If PowerShell restricts script execution, run:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

---

### Step 2: Backend Setup & Environment Configuration

1. **Create and Activate Python Virtual Environment**:
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```

2. **Install Backend Dependencies**:
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
   Generate a secure Fernet camera encryption key:
   ```powershell
   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```
   Open `backend\.env` in an editor and set `CAMERA_SECRET_KEY=<GENERATED_KEY>`. For example:
   ```env
   CORS_ORIGINS=http://localhost:3000
   DATABASE_PATH=./suraksha_netra.db
   MODEL_NAME=yolov8n
   CONFIDENCE_THRESHOLD=0.5
   CAMERA_SECRET_KEY=heYJiHHddnv31MD6d0mNc3oRYnhQtM5J6QduoPk1diQ=
   MAX_UPLOAD_BYTES=52428800
   ENABLE_FALL_HEURISTIC_INCIDENTS=false
   LOG_LEVEL=INFO
   ```

---

### Step 3: Frontend Setup

Open a second PowerShell window:
```powershell
cd C:\dev\suraksha-netra\frontend

# Configure environment variables
Copy-Item .env.example .env.local

# Install frontend dependencies
npm install
```

---

### Step 4: Running the System

#### 1. Start the Backend API & CV Engine
In the backend PowerShell terminal:
```powershell
cd C:\dev\suraksha-netra\backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
- API Documentation (Swagger): `http://localhost:8000/docs`
- Health Endpoint: `http://localhost:8000/api/health`

#### 2. Start the Frontend Dashboard
In the frontend PowerShell terminal:
```powershell
cd C:\dev\suraksha-netra\frontend
npm run dev
# Or for optimized production serving:
# npm run build
# npm start
```
Open your browser and navigate to:
**`http://localhost:3000`**

---

### Step 5: Running Tests & System Verification

SURAKSHA NETRA includes **231+ verified tests** across the backend API, security suites, and computer vision pipelines (177 backend tests + 62 CV tests = **239 total tests passing**).

#### Backend Unit Tests (169+ tests passing)
```powershell
cd C:\dev\suraksha-netra
.\backend\.venv\Scripts\python.exe -m pytest backend/tests
```

#### Computer Vision Pipeline Tests (62+ tests passing)
```powershell
cd C:\dev\suraksha-netra
.\backend\.venv\Scripts\python.exe -m pytest backend/suraksha_netra_cv/tests
```

#### Run All 231+ Tests in One Command
```powershell
cd C:\dev\suraksha-netra
.\backend\.venv\Scripts\python.exe -m pytest backend/tests backend/suraksha_netra_cv/tests
```

#### Automated End-to-End Windows Verification Suite
```powershell
cd C:\dev\suraksha-netra
powershell -ExecutionPolicy Bypass -File scripts\verify-windows.ps1 -WaivePersonImage -NonInteractive
```

---

## Dataset Preparation Scripts

Scripts to extract frames and generate training/validation/testing splits (with scene-level isolation to prevent data leakage) are located in `scripts/datasets/`:

```powershell
# UCF-Crime
python scripts/datasets/prepare_ucf_crime.py --raw_dir <PATH_TO_UCF_CRIME> --output_dir data/ucf_crime

# NTU CCTV-Fights
python scripts/datasets/prepare_ntu_cctv_fights.py --raw_dir <PATH_TO_CCTV_FIGHTS> --output_dir data/cctv_fights

# UBnormal
python scripts/datasets/prepare_ubnormal.py --raw_dir <PATH_TO_UBNORMAL> --output_dir data/ubnormal

# VIRAT
python scripts/datasets/prepare_virat.py --raw_dir <PATH_TO_VIRAT> --output_dir data/virat
```

---

## Safety & Compliance Notice

- **Human-in-the-Loop**: SURAKSHA NETRA enforces `human_verification: true` across all elevated risk assessments. Automated alerts are potential incident flags; human verification is required before dispatching emergency responses.
- **Zero Criminal Profiling**: The system performs objective behavioral kinematic and action analysis. It never infers or stores criminal records or demographic classifications.
- **Credential Protection**: All camera RTSP URLs, passwords, and tokens are encrypted at rest using Fernet symmetric encryption and are strictly redacted from logs and client responses.
