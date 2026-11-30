# SURAKSHA NETRA FastAPI backend

This service owns camera registration, persistent incidents, and real YOLOv8 inference. It uses the existing `suraksha_netra_cv` package without mocked detections.

## Reproducible setup

Supported Python: **3.11–3.13**.

```powershell
cd backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn main:app --reload --port 8000
```

The detector is configured for `yolov8n` by default. On the first process startup, Ultralytics downloads `yolov8n.pt` into its cache if it is not already present. For deterministic deployment, pre-download the weight during the image build or mount/package it and set `MODEL_NAME` to the local model path. The process does not recreate the detector per request.

## Environment

`backend/.env` must be UTF-8 (a byte-order mark is accepted). Windows PowerShell 5.1 `>` and `Out-File` write UTF-16, which is rejected with an explicit message. `SURAKSHA_ENV_FILE` replaces the default `backend/.env` path; the verification script uses it for isolated instances. Real environment variables always take precedence over the file.

- `CORS_ORIGINS`: comma-separated exact frontend origins, for example `http://localhost:3000,https://your-frontend.vercel.app`.
- `DATABASE_PATH`: SQLite path. Use a mounted persistent volume in deployment; an ephemeral filesystem will lose incidents on redeploy.
- `MODEL_NAME`: Ultralytics model name or local `.pt` path; default `yolov8n`.
- `CONFIDENCE_THRESHOLD`: decimal from 0 to 1; default `0.5`.
- `MAX_UPLOAD_BYTES`: maximum upload size; default 50 MiB.
- `CAMERA_SECRET_KEY`: **required to register cameras.** Fernet key that encrypts RTSP sources (which may contain credentials) at rest. Generate with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`. If it is lost, stored sources cannot be recovered; if it leaks, store it in a secrets manager and rotate it.
- `ENABLE_FALL_HEURISTIC_INCIDENTS`: default `false`. The fall heuristic is an unvalidated aspect-ratio rule; it is reported in detection responses but creates no incidents unless this is `true`.

## API

- `GET /api/health` — `status=ready` only when the detection model is loaded **and** a real `SELECT 1` against the database succeeds. Also reports camera-store and camera-registration readiness.
- `GET /api/system/status` — same readiness payload.
- `POST /api/detect/image` — multipart fields `file` and optional `camera_id`; returns actual detections, `bbox`, confidence, and `person_count`.
- `POST /api/detect/video` — multipart video; decodes and runs inference on every readable frame and returns per-frame results. This is synchronous and should be moved to a job queue for long videos.
- `GET/POST /api/cameras` — registry. Camera IDs are UUIDs. Responses contain `source_display` (scheme, host, port, path only), never credentials or query strings. `people` is `null` until a live pipeline exists.
- `POST /api/cameras/{id}/start` — returns **501** in Milestone 1: stream ingestion is not implemented, so no camera is ever reported as live.
- `POST /api/cameras/{id}/stop` — idempotent status read.
- `GET/PATCH /api/incidents/{id}` and `/api/alerts/{id}` — persistent incident review workflow.

Compatibility aliases without `/api` remain for local frontend development.

## Verification

The repository intentionally contains no fabricated person or blank test images. Run the unit tests after dependencies are installed:

```powershell
python -m unittest discover -s backend\suraksha_netra_cv\tests -v
python -m unittest discover -s backend\tests -v
```

The `backend\tests` suite covers credential encryption, redaction, source validation, registry persistence, and legacy-plaintext migration. It needs only `cryptography`.

For real inference, use two separate local files and inspect the returned JSON. A person image must produce only model-produced detections; a blank image should return HTTP 200 with `detections: []` and `person_count: 0`. Model initialization and inference failures return 503/502 and are not converted into zero detections.

```powershell
$person = @{ file = Get-Item .\person.jpg; camera_id = 'verification-person' }
Invoke-RestMethod -Uri http://localhost:8000/api/detect/image -Method Post -Form $person
$blank = @{ file = Get-Item .\blank.jpg; camera_id = 'verification-blank' }
Invoke-RestMethod -Uri http://localhost:8000/api/detect/image -Method Post -Form $blank
```

Webcam frames use the same image endpoint: the browser must capture a frame, POST it as multipart `file`, and associate the returned result with that frame timestamp. This repository does not claim webcam verification until a browser-to-backend session is run against a deployed backend. The frontend's `NEXT_PUBLIC_API_URL` must contain only the public backend origin and never credentials.

## Separate deployment

Deploy this directory to a Python service (Render, Railway, Fly.io, or a container host), not as a Vercel frontend function. Start command:

```text
python -m uvicorn main:app --host 0.0.0.0 --port $PORT
```

Configure `CORS_ORIGINS` with the exact Vercel frontend URL, provide a persistent disk for `DATABASE_PATH`, and cache or package the model weights. Set the Vercel project variable `NEXT_PUBLIC_API_URL=https://your-backend.example.com`. Secrets must remain server-side.
