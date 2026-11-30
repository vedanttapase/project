# SURAKSHA NETRA — Project Status

Last updated: 2026-11-05 (Milestone 1 — **not closed**)

Milestone 1 closes only when the Windows verification run (`scripts/verify-windows.ps1`) produces `RESULTS.md` with OVERALL `PASS`, or `PASS WITH WAIVERS` with the waiver accepted. Milestone 2 may not begin before that. This sandbox has no Windows, no PowerShell, no network and no FastAPI/Ultralytics/Node packages, so the Windows run has **not** been executed by the developer of these changes.

## What was executed in this session

Environment: Linux sandbox, Python 3.12, no network. Everything below was run, not inferred.

| Test | Result | Notes |
|---|---|---|
| Backend unit tests (`backend\tests`) | **119 OK, 0 skipped** | 18 camera security, 8 env loader, 20 event engine, 11 auth, 11 evidence, 7 migrations, 35 service layer, 9 pipeline. |
| CV suite (`backend\suraksha_netra_cv\tests`), original code, 15.6 ms clock, stub `ultralytics` | **2 failures**: `0.0 not greater than 0` (`test_detector_inference_mock`, `test_detector_with_synthetic_frames`); `ran=18 skipped=0 exit=1` | Reproduces the reported T02 signature. The stub only satisfies `patch("ultralytics.YOLO")`; the tests mock all inference. |
| CV suite, fixed code, same 15.6 ms clock, stub | **18 OK** | |
| CV suite, fixed code, normal clock, no stub | 13 OK, 5 skipped | Shows the skips a machine without Ultralytics produces. Not acceptable for Windows T02. |
| `verify_helpers.py` commands on scratch SQLite files | Pass | Missing DB not created; needle results as ordered lists; no output key collides case-insensitively; original output reproduced the collision (`Veri***` and `veri***`). |
| Python syntax check, all edited Python files | Pass | |

**Not executed here, so not verified:**
- `scripts/verify-windows.ps1` (no PowerShell in the sandbox; the file was checked for ASCII-only content and reviewed by hand).
- Any HTTP behaviour of `main.py`: registration 201/422/503, start 501, stop 200, CORS, health. FastAPI is not installable here.
- Real YOLO inference and `yolov8n.pt` loading (Ultralytics and weights unavailable).
- Camera encryption over a real database through the API (unit-tested at the registry level only).
- Frontend `pnpm install`, `pnpm build` and the production server (no packages, no network). Frontend files were not changed.

## First Windows run: each reported item

| # | Reported failure | Cause found | Change made | Verified here |
|---|---|---|---|---|
| 1 | `backend\.env` missing, key not configured | Operator setup. The key itself was not in the upload and was not examined. Also, a Windows-written `.env` could be UTF-16 or carry a BOM, which the loader could not parse. | `env_loader.py`: UTF-8 with BOM accepted, UTF-16 rejected with a clear message, `SURAKSHA_ENV_FILE` override. `main.py` and `verify_helpers.py` use the same resolver, so both read `backend\.env` identically. Setup guide documents UTF-8. | Yes: 3 new env tests pass. Key not printed or inspected. |
| 2 | PowerShell 5.1 "duplicated keys 'Veri***' and 'veri***'" | `inspect-db` keyed results by needle prefix. Two needles share the prefix `Veri`/`veri` after case folding. PowerShell 5.1 `ConvertFrom-Json` treats keys differing only by case as duplicates. | Needle results are returned as ordered lists (`needle_hits`, `needle_hit_count`). No output key differs only by case. | Yes: original output shows the collision; new output checked. |
| 3 | B05, R01 (503), R02, E01, E02, E04 (503 not 422) | Key missing. Also, `create_camera` checked the key before validating the source, so an invalid source got 503 when no key was set. | Source is validated before the key check, so a malformed source is always 422 without echoing it. Registration logic otherwise unchanged. | Unit tests: registry, redaction, no-echo validation. HTTP not verified. |
| 4 | Start/stop returned 404 | The 501 route already existed. Registration had failed, so the script requested `/api/cameras//start` with an empty ID, which matches no route. | Stop always returns `is_streaming: false` (never derived from stored state). Script refuses to send these requests without a camera ID and records BLOCKED. | HTTP not verified. |
| 5 | T02: `exit=1, ran=18, skipped=0` | Two tests assert `processing_time_ms > 0`. The detector timed inference with `time.time()`, which can have roughly 15.6 ms resolution on Windows. A mocked inference finishes inside one tick and reports 0.0. | Duration measured with `time.perf_counter()`. Assertions unchanged. | Yes: original fails with the same signature under a 15.6 ms clock; fixed code passes all 18. Not run on real Windows. |
| 6 | F01: `corepack` not recognized | `Invoke-Native 'corepack'` threw CommandNotFoundException, which the helper does not catch, so F01 recorded an exception. | F01 checks `pnpm --version` against the `packageManager` pin directly. Corepack is not called. | No (no PowerShell). |
| 7 | Verification script robustness | Exceptions outside checks ended the run before reports. BLOCKED never counted as a failure. Setting an override to `''` on Windows removes the variable, so the "no key" instances loaded the key from `.env`. | Whole run in try/catch/finally; `RESULTS.md` and `results.json` always written; any non-PASS/WAIVED status fails the run; isolated instances use `SURAKSHA_ENV_FILE` pointing at an empty file and `$null` to remove the key. N05 checks legacy needles with the correct needle set. | No (no PowerShell). |
| 8 | Database safety | The run wrote a test camera and incidents into the user's real database. | Every server instance uses an isolated copy. D01 backs up the real database; D04 verifies the copy; D05 proves the real database hash is unchanged at the end. | No (no PowerShell). |
| 9 | Frontend | Working per the report. | Not changed. | Not re-run. |

Changed test expectations: T01 now expects 119 tests (was 23). T02 still expects 18.

## Milestone 1 acceptance criteria

Legend: **VERIFIED** = executed here and passed. **CODE ONLY** = changed and checked by reading or syntax only. **BLOCKED** = cannot run here; requires the Windows run.

| # | Expected item | State | Evidence |
|---|---|---|---|
| 1 | Clean repository structure | CODE ONLY | Duplicate `backend\suraksha_netra_cv\requirements.txt` still present. |
| 2 | Correct application health checks | CODE ONLY | `/api/health` runs `SELECT 1`; HTTP not executed here. |
| 3 | Accurate model readiness | BLOCKED | Needs real Ultralytics and `yolov8n.pt`. |
| 4 | Secure camera credential handling | VERIFIED (unit) / CODE ONLY (HTTP) | 18 security tests pass; 422 path and key gating changed, HTTP not run. |
| 5 | Duplicate code resolution | VERIFIED (earlier) | Backend CV copy retained. |
| 6 | Working backend tests | PARTIAL | Backend 119/119 verified. CV 18/18 verified only with a stub and a Windows-like clock. Real Ultralytics pending. |
| 7 | Frontend install and production build | BLOCKED | No packages or network. |
| 8 | Updated documentation | VERIFIED (files written) | This file, `WINDOWS_SETUP.md`, `backend/README.md`, `.env.example`. |
| 9 | Windows verification `RESULTS.md` OVERALL PASS | BLOCKED | Run `scripts/verify-windows.ps1` on Windows. |

## What is genuinely working (based on evidence above)

- Credential encryption at rest, credential-free `source_display`, legacy plaintext migration with backup and VACUUM. Unit-tested.
- Registry persistence, UUID IDs, listing without credentials. Unit-tested at the registry level.
- Env loading with clear errors for malformed or UTF-16 files. Unit-tested.
- CV tracker and detection result structures. Unit-tested.

## What is not working or not implemented

- **Camera streaming does not exist.** `POST /api/cameras/{id}/start` returns 501 for an existing camera and 404 for an unknown ID. No camera is ever reported as live, and no fake feed is produced. Milestone 3.
- Authentication and authorization absent on every endpoint (critical, Milestone 8). Do not expose the server beyond a trusted network.
- Pose keypoints are unused for analysis; fall heuristic is experimental and creates incidents only with `ENABLE_FALL_HEURISTIC_INCIDENTS=true`.
- Tracker is centroid-based (Milestone 4).
- Dashboard still has hardcoded site and operator identity, and several buttons only show toasts (Milestone 2).
- Video upload is synchronous and blocks the event loop; upload size is checked after the whole file is read (Milestone 7).
- No migrations framework; schema is created per request (Milestone 2).
- `@app.on_event("startup")` is deprecated in current FastAPI (Milestone 2).
- `detector.py` appends `.pt` to `MODEL_NAME` unconditionally (`/models/custom.pt` becomes `custom.pt.pt`).

## Next steps

1. On Windows, run the automated unit tests:
   - `backend\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v`, expect 119 OK.
   - `backend\.venv\Scripts\python.exe -m unittest discover -s backend\suraksha_netra_cv\tests -v`, expect 18 OK with no skips.
2. Run `scripts\verify-windows.ps1 -PersonImage <photo>` (see `WINDOWS_SETUP.md`, section 13). Send `RESULTS.md` and `logs`.
3. Milestone 2 starts only after step 2 shows OVERALL PASS or PASS WITH WAIVERS accepted.

## Core product modules added (pure Python, stdlib only, no new dependencies)

These are the parts of the product that can be tested without a camera, network or Windows host. They are **not yet wired into `main.py`**, so the running API does not use them yet.

| Module | What it does | Tests |
|---|---|---|
| `backend/event_engine/` | Restricted-zone entry, loitering with dwell time, crowd-density threshold. Foot-point zone test, transition-only events, injected timestamps. | `tests/test_event_engine.py`: 20 OK |
| `backend/auth_core.py` | PBKDF2-HMAC-SHA256 password hashing (600k iterations), constant-time verify, password policy, roles (admin, operator, viewer) and permission map. | `tests/test_auth_core.py`: 11 OK |
| `backend/evidence_store.py` | JPEG/PNG magic-byte validation, server-generated filenames, traversal and symlink-escape rejection, size limit, atomic writes, retention purge limited to evidence-format files. | `tests/test_evidence_store.py`: 11 OK |
| `backend/db_migrations.py` | Versioned additive migrations (users, event_rules, app_settings, detection_records, evidence, events, operator_actions). Read-only pending check. SHA-256-verified backup before the first write. Per-migration transactions. | `tests/test_db_migrations.py`: 7 OK |

Running the full backend suite: `python -m unittest discover -s tests` gives **119 tests, all OK** in this sandbox.

A regression found and fixed while building the migration module: the pending-migration check originally created its ledger table in the live database *before* the backup, so the backup did not match the original file. The check is now read-only, and a regression test covers it.

## Not implemented yet (requires hardware, network or Windows to build and test)

- Camera capture workers (webcam, USB, RTSP) with reconnection, FPS and latency metrics.
- YOLO inference loop, ByteTrack/BoT-SORT tracking, and wiring of the event engine to live tracks.
- FastAPI routes for login, RBAC enforcement, rules, incidents, evidence and WebSocket alerts.
- Next.js dashboard for live monitoring, incidents, analytics and settings.
- Windows `setup`, `start`, `stop` and `health-check` scripts for the full application.
- End-to-end tests against a real webcam or RTSP stream.

## Integration status (this pass)

Connected in code and tested against a real temporary SQLite database, real Fernet encryption, real evidence files, and real JPEG encoding and decoding through OpenCV:

- `backend/product_store.py` is the service layer: users and sessions (hashed passwords, server-side tokens stored as SHA-256 hashes, expiry, revocation, timing-equalised login), role checks, cameras (reusing `camera_registry`, encrypted sources), event rules (validated by `event_engine.build_rule`), detection history, incidents with status workflow, operator action history, evidence retrieval and analytics.
- `backend/event_pipeline.py` connects per-frame tracks to the rules. On a trigger it saves one real JPEG snapshot and writes the evidence, incident, and event rows in one transaction. If the database write fails, the evidence file is removed. Frames are validated on every call.
- Migration 4 (`sessions`) was added. The migration test suite was updated.

**Not yet connected to a running server.** None of this is reachable over HTTP yet. The FastAPI routes, the WebSocket channel, the camera capture workers with YOLO and tracking, and the Next.js dashboard are still unbuilt. This sandbox cannot install FastAPI, uvicorn, Ultralytics or Node packages, so those parts cannot be built or tested here.


## API, camera workers and WebSocket (written this pass; not yet run on Windows)

New files: `backend/app.py` (FastAPI routes), `backend/camera_worker.py` (OpenCV workers and manager), `backend/ws_hub.py` (WebSocket fan-out), `backend/settings.py` (configuration), `backend/create_admin.py` (first user).

Tested here (real video file read by OpenCV, real SQLite, real JPEG encoding):
- Camera worker: streams real frames at paced speed, publishes live JPEG frames, reports a missing source as reconnecting with the real error, stop() interrupts backoff, releases the device, and raises incidents with snapshots from real frames. 7 tests, run 4 times without failure.
- The inference test in that suite uses a colour-segmentation TEST DOUBLE in place of YOLO. It is labelled as such in the test file. The real PersonDetector has not been run here.
- WebSocket hub: thread-safe delivery, per-client bounded queues, drop-oldest for slow clients. 6 tests.

NOT tested anywhere yet: every FastAPI route (FastAPI cannot be installed in this sandbox), the WebSocket endpoint, real YOLO inference, webcam or RTSP capture, the Next.js dashboard, and the Windows scripts for the full application.

Known limitations of the current design:
- Tracking uses the centroid tracker in the existing PersonDetector, not ByteTrack or BoT-SORT.
- Each running camera loads its own YOLO model. Memory grows with the number of cameras.
- The live view and snapshots use the annotated frame, so evidence images include the drawn boxes.
- The WebSocket token is sent as the first message, not in the URL.
- The login throttle is in memory and resets on restart.
- Operator actions are read per incident (GET /api/incidents/{id}/history); there is no global action list endpoint yet.
- The frontend has not been changed.
