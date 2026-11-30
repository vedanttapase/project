# SURAKSHA NETRA — Repository Audit

Audit performed against the uploaded `suraksha-netra-development.zip` (baseline Git commit `dab0120`).
Every statement below was checked against the files; items marked *unverified* were not executed.

## 1. Architecture as found

| Area | Location | State |
|---|---|---|
| Frontend | `app/`, `components/ui/button.tsx`, `lib/utils.ts` | Next.js 16 / React 19 / Tailwind 4. One dashboard page (`app/page.tsx`). Other nav items change only the breadcrumb label. |
| Backend API | `backend/main.py` | FastAPI, SQLite via raw `sqlite3`, no ORM, no migrations framework. |
| CV engine | `backend/suraksha_netra_cv/suraksha_netra_cv/detector.py` | YOLOv8 person detection (Ultralytics), centroid tracker, raw pose keypoints (optional), aspect-ratio fall heuristic. |
| CV tests | `backend/suraksha_netra_cv/tests/test_detector.py` | 18 unittest cases. 5 require Ultralytics and skip when it is absent. |
| Config | `backend/.env.example`, `backend/suraksha_netra_cv/configs/default.yaml` | `default.yaml` is **not read by any code**. |
| Database | `backend/main.py` (`connection()`) | Two tables created inline on every request. No migrations, no indexes beyond primary keys, no foreign keys. |

No Git repository existed. A baseline commit was created before any modification so every change is reviewable.

## 2. Duplicate and stale code

Three copies of the CV module were found:

- `.incoming/cv-latest/source.zip`, `.incoming/cv-module.zip`, `.incoming/cv-module/suraksha_netra_cv.zip` — archives of the same 16-file package.
- `.incoming/cv-source/` and `.incoming/cv-latest/` — extracted copies. They are identical to each other.
- `backend/suraksha_netra_cv/` — the copy the backend imports.

**Critical difference:** `.incoming/cv-source/.../detector.py` catches inference exceptions and returns `DetectionResult(detections=[], person_count=0)`. That converts model failures into "zero people", which is the exact behavior the requirements prohibit. The backend copy re-raises as `RuntimeError`, which `main.py` maps to HTTP 502. **The backend copy is the one kept.**

Verification that nothing depends on `.incoming/`: a grep across all source, config, and documentation files outside `.incoming/` found zero references. `.incoming/` was moved to `/home/claude/archive/incoming-2026-10-29/` (outside the repository) and remains in Git history at the baseline commit.

Other duplication and stale artifacts:
- Committed `__pycache__/*.pyc` files (Python 3.13). Removed and git-ignored.
- `backend/suraksha_netra_cv/requirements.txt` duplicates `backend/requirements.txt` with different, looser pins. Left in place; to be removed in Milestone 2 after the backend requirements are the single source.
- The handoff document `.incoming/cv-module/HANDOFF_VERIFICATION.md` lists `FASTAPI_INTEGRATION_EXAMPLE.py` and `CAPABILITY_MATRIX.md` as present in the archive. **Neither file is in any archive.** It also claims "Windows verified", which was never tested. Treat that document as unreliable.
- Root `package.json` name was `my-project`.

## 3. Implemented and working (verified where marked)

- YOLOv8 person inference on real images through `PersonDetector.infer()`. *Unverified in this environment: Ultralytics is not installed and no network was available to fetch it or the weights.*
- Image upload endpoint decoding with OpenCV. *Verified by code reading only; FastAPI is not installed here.*
- Incident list, detail, and PATCH with status validation. *Code reading only.*
- Centroid tracker unit behaviour (ID assignment, persistence, new-person handling). *Verified: 5 tests pass.*
- Structured detection `to_dict()` serialization. *Verified: 2 tests pass.*

## 4. Broken or misleading

| # | Finding | Evidence | Impact |
|---|---|---|---|
| B1 | **Camera "start" fakes a live state.** | `start_camera` set `state='running'` with no stream. The dashboard rendered "LIVE • 14:32:08" on every card regardless of state. | Violates "never show a camera as LIVE unless it is receiving frames." **Fixed** (501 + UI "NO LIVE FEED"). |
| B2 | **Fabricated camera fields.** | `GET /cameras` returned `people=0`, `tone`, and `scene` hardcoded. | Fake people counts. **Fixed** (`people: null`). |
| B3 | **Health check checks file existence, not the database.** | `"database": DB.exists()`. | A corrupt or unwritable DB reported healthy. **Fixed** (`SELECT 1`). |
| B4 | **Fall heuristic writes High-severity incidents.** | `detect_image` inserted "Possible fall" incidents on any aspect-ratio match. | Unvalidated rule produced alert records. **Fixed** (off by default, behind `ENABLE_FALL_HEURISTIC_INCIDENTS`). |
| B5 | **Next.js build errors suppressed.** | `next.config.mjs`: `ignoreBuildErrors: true`. | TypeScript errors cannot break the build. **Fixed** (flag removed). Whether the build now passes is *unverified*. |
| B6 | **Dashboard heading hardcoded** to "WEDNESDAY, OCTOBER 29, 2026 14:32" and "Good afternoon". | Literal strings in `page.tsx`. | Static date presented as current. **Fixed** (computed on client after mount). |
| B7 | **Footer "Last sync: just now"** was unconditional text. | Literal. | **Fixed** (shows real database status). |
| B8 | **Camera-ID collisions and information leak.** | `CAM-` + first 8 hex chars of SHA-256 of the source. Same source re-registered via `INSERT OR REPLACE` silently overwrote the prior record. | **Fixed** (UUID4, no replace). |
| B9 | **Nav items do nothing.** | "Live cameras", "Alerts & incidents", "People & zones", "System health" all set the same `active` label and render the same overview. | Buttons that do nothing. *Not fixed — Milestone 2.* |

## 5. Security findings

| # | Severity | Finding | Status |
|---|---|---|---|
| S1 | **Critical** | **RTSP credentials stored and returned in plaintext** (`cameras.source`, returned by `GET /cameras`). | **Fixed.** Fernet encryption at rest; `source_display` is credential-free. Legacy rows are migrated and `VACUUM` purges the old plaintext from free pages. Unit tests check that the database bytes contain no password. |
| S2 | **Critical** | **No authentication or authorization on any endpoint**, including camera registration, incident modification, and image/video upload. | *Open — Milestone 8.* Do not expose this server beyond a trusted network. |
| S3 | High | Pydantic 422 responses echo rejected input. A malformed camera `source` containing a password would be returned to the caller. | **Fixed:** `source` has no pydantic length or pattern constraint; validation errors never include the input. Tested. |
| S4 | High | CORS `allow_credentials=True` with `allow_methods=["*"]`, `allow_headers=["*"]`. Origins are configurable but default to localhost only. | *Open — tighten with auth in Milestone 8.* |
| S5 | Medium | Upload size is enforced after the whole file is read into memory. | *Open — Milestone 7 (streaming upload).* |
| S6 | Medium | Video endpoint runs synchronous CPU inference inside an `async def` handler, blocking the event loop for the duration of the video. | *Open — Milestone 7 (job queue).* |
| S7 | Medium | Camera secret key defaults to unset and camera registration fails closed. Good, but there is no key rotation procedure. | *Documented; rotation open — Milestone 8.* |
| S8 | Low | `CAMERA_SECRET_KEY` is read from the process environment only. A `.env` file must never be committed; `.gitignore` now excludes it. | Fixed (ignore rules). |

## 6. Mock, simulated, and placeholder data still in the product

These are **not** fixed in Milestone 1 and must be removed or wired to real data in Milestone 2:

- Hardcoded site name "Central Transit Hub" and operator identity "Riya Kapoor" / "RK" / "Duty operator" in the sidebar and header.
- Greeting uses the hardcoded name "Riya" (see above).
- "AVG. RESPONSE" shows a dash with a static caption; there is no response-time data source.
- Export report, Layout, Filters, Help center, and "View incident history" buttons only show toasts.
- Notification bell shows a red dot unconditionally.
- Severity filter options ("Info", "Low", "Medium") are hardcoded; the backend has no severity vocabulary or validation, so the filter values are not defined by any contract.
- Incident status values the frontend styles ("Monitoring") do not appear in the backend's allowed set.

## 7. Technical debt

- No migrations: schema created ad hoc with `CREATE TABLE IF NOT EXISTS` on every request. Opens a new SQLite connection per request.
- `@app.on_event("startup")` is deprecated in current FastAPI in favour of lifespan handlers. Works; should move in Milestone 2.
- `DetectionConfig`, `enable_pose`, and `configs/default.yaml` are not used by the API.
- Two route aliases per endpoint (`/api/...` and `/...`) for legacy frontend compatibility. Retain until the frontend migration in Milestone 2 is complete, then remove.
- `detector.py` always appends `.pt` (`YOLO(f"{model_name}.pt")`), so `MODEL_NAME=/models/custom.pt` resolves to `custom.pt.pt`. The weight file is not validated before use.
- `shadcn` / `@base-ui/react` are declared, but only `components/ui/button.tsx` uses them and nothing imports that button.
- `@vercel/analytics` is included in production builds regardless of deployment target.
- No frontend tests of any kind.
- Frontend uses `React.ReactNode` without importing React; this works through the global `React` namespace in `@types/react`, but was not type-checked here.

## 8. Missing (by milestone)

| Capability | Milestone |
|---|---|
| Real RTSP/webcam ingestion and reconnection | 3 |
| ByteTrack / BoT-SORT replacement of centroid tracker | 4 (decision recorded; placed at the tracking milestone so it can be tested on recorded footage) |
| Pose keypoint use for posture analysis | 5 |
| Temporal action recognition (violence, fall) | 5 |
| Incident lifecycle beyond the existing four statuses; event cooldown; duplicate suppression | 6 |
| Evidence capture and secure storage | 7 |
| Multi-camera processing queues and backpressure | 7 |
| Authentication, RBAC, audit logs, rate limiting, WebSocket auth | 8 |
| Production deployment verification | 8 |

## 9. Recommended architecture (target)

- **Backend:** FastAPI with lifespan startup, SQLAlchemy 2.x models, Alembic migrations, PostgreSQL in production and SQLite for local development.
- **Camera workers:** one supervised worker per camera (thread or process) with a bounded frame queue; the API process never performs inference inline.
- **Realtime:** WebSocket endpoint fed from an in-process event bus, authenticated per connection.
- **Frontend:** Next.js with typed API client generated from the FastAPI OpenAPI schema; the live view renders server-sent bounding boxes over the video element.

## 10. Prioritized plan

1. **Milestone 1 (this pass):** repository hygiene, camera credential protection, honest health and camera state, build-error suppression removed. *Remaining M1 work is listed in `PROJECT_STATUS.md`.*
2. **Milestone 2:** SQLAlchemy models and migrations; remove remaining dashboard mock data; make every navigation item and button real or remove it.
3. **Milestone 3:** camera workers for webcam and RTSP with heartbeat, reconnect, and bounded queues. This is the first point at which a camera may show as live.
4. **Milestone 4:** Ultralytics tracker (ByteTrack) on recorded footage; tracking-consistency tests.
5. **Milestone 5–6:** pose-based and temporal detectors, validated against labelled footage before their event types are enabled.
6. **Milestone 7–8:** evidence store, authentication, RBAC, audit logging, deployment verification.
