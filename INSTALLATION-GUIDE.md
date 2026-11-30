# SURAKSHA NETRA — INSTALLATION & DEPLOYMENT GUIDE

**System Version:** SURAKSHA NETRA 1.0.0 (Production Candidate)  
**Target Operating System:** Windows 10 / Windows 11 (64-bit)  
**Target Architecture:** x86_64 (Optimized for AMD Ryzen 5 7600X & multi-core processors)  
**Date:** 2026-11-16

---

## 1. System Requirements & Prerequisites

### 1.1 Hardware Specifications
- **CPU:** AMD Ryzen 5 7600X (6 Cores / 12 Threads) or equivalent multi-core x86_64 processor.
- **RAM:** Minimum 8 GB (16 GB DDR5 recommended).
- **Storage:** 10 GB free disk space on SSD.
- **Network:** 100 Mbps Ethernet/Wi-Fi for RTSP camera feeds and WebSocket clients.

### 1.2 Software Prerequisites
Ensure the following runtimes are installed and added to the Windows system `PATH`:
1. **Python 3.12 (64-bit):** [python.org](https://www.python.org/downloads/) — *Check "Add Python to PATH" during setup.*
2. **Node.js 18.x or 20.x LTS:** [nodejs.org](https://nodejs.org/) — *Includes npm 10+.*
3. **Microsoft Visual C++ 2015–2022 Redistributable:** Required by OpenCV and PyTorch CPU binaries.
4. **Git for Windows:** Optional, for cloning repository.

---

## 2. Directory Layout & Model Weights

The release bundle is structured as follows:

```
suraksha-netra/
├── backend/
│   ├── app.py                      # FastAPI core backend service
│   ├── risk_engine.py              # XGBoost 9-D kinematic risk classifier
│   ├── female_safety.py            # Female safety & behavioral threat engine
│   ├── event_pipeline.py           # Multi-modal surveillance event pipeline
│   ├── product_store.py            # SQLite database store & incident ledger
│   ├── ws_hub.py                   # High-throughput pub/sub WebSocket hub
│   ├── yolov8n.pt                  # Pre-cached YOLOv8n detector weights (6.5 MB)
│   ├── yolov8n-pose.pt             # Pre-cached YOLOv8n-pose weights (6.8 MB)
│   ├── models/
│   │   └── risk_model.joblib       # Pre-trained UCF-Crime risk classifier
│   └── suraksha_netra_cv/          # Core CV inference package
├── frontend/
│   ├── src/app/                    # Next.js 14 App Router dashboard & alerts
│   ├── package.json
│   ├── tailwind.config.ts
│   └── tsconfig.json
├── scripts/
│   ├── run_20_acceptance_tests.py # Full 20 formal acceptance tests runner
│   └── benchmark_hardware_performance.py # Hardware benchmark suite
├── AI-MODEL-STATUS.md
├── FEMALE-SAFETY-EVALUATION.md
├── PERFORMANCE-REPORT.md
├── FINAL-TEST-REPORT.md
├── INSTALLATION-GUIDE.md
├── USER-GUIDE.md
└── KNOWN-LIMITATIONS.md
```

---

## 3. Step-by-Step Installation

### Step 3.1: Python Virtual Environment Setup
Open PowerShell as Administrator (or standard user with script execution rights):

```powershell
# Navigate to the backend directory
cd "C:\Users\Vedant Tapase\.gemini\antigravity\scratch\suraksha-netra\backend"

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

> [!TIP]
> If PowerShell blocks script activation, run:  
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

### Step 3.2: Install Backend Dependencies
With the `.venv` active, install the validated dependencies:

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

Verify that PyTorch CPU runtime and Ultralytics are functional:
```powershell
python -c "import torch, ultralytics, cv2, xgboost; print('Backend dependencies loaded successfully!')"
```

### Step 3.3: Environment Configuration
Create or verify `backend/.env`:

```ini
MODEL_NAME=yolov8n
ENABLE_POSE=true
CONFIDENCE_THRESHOLD=0.50
CAMERA_SECRET_KEY=suraksha-netra-secret-key-prod-2026
ALLOW_UNTRAINED_FALLBACK=true
ENABLE_FALL_HEURISTIC_INCIDENTS=false
```

### Step 3.4: Initialize Database & Seed Default Admin
Initialize the SQLite schema and seed the initial admin account:

```powershell
python create_admin.py
```
*Default Credentials:*
- **Username:** `admin`
- **Password:** `AdminSecure2026!`
- **Role:** `admin`

---

## 4. Frontend Installation & Production Build

### Step 4.1: Install Node Dependencies
Open a second PowerShell window and navigate to `frontend`:

```powershell
cd "C:\Users\Vedant Tapase\.gemini\antigravity\scratch\suraksha-netra\frontend"

# Install npm packages
npm install
```

### Step 4.2: Frontend Environment Configuration
Create or verify `frontend/.env.local`:

```ini
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_WS_URL=ws://localhost:8000/ws
```

### Step 4.3: Compile Next.js Production Build
Run the production build to compile static pages and verify 0 TypeScript/ESLint errors:

```powershell
npm run build
```
Expected output: `✓ Generating static pages (13/13) ... BUILD EXIT CODE: 0`.

---

## 5. Starting the Complete System

### Terminal 1: Launch FastAPI Backend
```powershell
cd "C:\Users\Vedant Tapase\.gemini\antigravity\scratch\suraksha-netra\backend"
.\.venv\Scripts\Activate.ps1
uvicorn app:app --host 0.0.0.0 --port 8000
```
*Backend will be live at `http://localhost:8000` (API docs at `http://localhost:8000/docs`).*

### Terminal 2: Launch Next.js Production Frontend
```powershell
cd "C:\Users\Vedant Tapase\.gemini\antigravity\scratch\suraksha-netra\frontend"
npm run start -p 3000
```
*Frontend will be live at `http://localhost:3000`.*

---

## 6. System Verification & Self-Test

To execute the 20 formal system acceptance tests:

```powershell
cd "C:\Users\Vedant Tapase\.gemini\antigravity\scratch\suraksha-netra"
.\backend\.venv\Scripts\python.exe scripts\run_20_acceptance_tests.py
```
Verify that all **20/20 tests report `[PASS]`**.

To execute the hardware performance benchmark:
```powershell
.\backend\.venv\Scripts\python.exe scripts\benchmark_hardware_performance.py
```

To run the dedicated Female Safety unit test suite:
```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend\tests\test_female_safety.py
```
