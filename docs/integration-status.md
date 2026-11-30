# SURAKSHA NETRA — System Integration & Implementation Status

**Document Version:** 1.0.0  
**Last Updated:** 2026-10-29  
**Status Key:**
- `In Progress` — Active implementation underway
- `Pending` — Scheduled for implementation, awaiting prerequisite dependencies
- `Blocked` — Implementation obstructed by external dependency or defect
- `Complete` — Fully implemented, tested, and verified

---

## 1. High-Level Module Status

| Module | Core Responsibility | Stack / Tech | Current Status | Notes |
|--------|---------------------|--------------|----------------|-------|
| **Frontend UI / Console** | Operations dashboard, camera grid, alert triage, incident response, analytics charts, settings | Next.js 14, TypeScript, Tailwind CSS, SWR, Recharts, Lucide Icons | **In Progress** | Component architecture, page routing, SWR hooks, dark surveillance theme underway |
| **Backend API Gateway** | Authentication, CRUD operations, database persistence, WebSocket broker, RBAC enforcement | FastAPI / Python, PostgreSQL, Redis, SQLAlchemy, Pydantic | **Pending** | API contracts defined in `docs/api-contracts.yaml`; awaiting backend scaffolding |
| **AI Inference Engine** | Video stream decoding, computer vision inference (intrusion, fire, weapon, crowd, etc.), bounding box generation | YOLOv10 / TensorRT, OpenCV, RTSP Stream Manager, Event Queue | **Pending** | Models and telemetry schema standardized; awaiting engine deployment |

---

## 2. API Endpoint Implementation Status

All 21 REST API endpoints specified in the canonical system contract:

| # | HTTP Method | Endpoint Path | Primary Responsibility | Frontend Status | Backend Status | AI Engine Dependency | Notes / Validation Status |
|---|-------------|---------------|------------------------|-----------------|----------------|----------------------|---------------------------|
| 1 | `POST` | `/auth/login` | Authenticate operator & issue JWT token | **In Progress** | **Pending** | N/A | LoginForm and `useAuth` hook in development |
| 2 | `GET` | `/auth/me` | Fetch active user profile & RBAC permissions | **In Progress** | **Pending** | N/A | Session validation via `useAuth` SWR hook |
| 3 | `GET` | `/cameras` | Paginated camera inventory with status filter | **In Progress** | **Pending** | N/A | Grid view, status badges, and search filter |
| 4 | `POST` | `/cameras` | Register new surveillance camera & RTSP URI | **In Progress** | **Pending** | RTSP stream validation | Camera onboarding modal in development |
| 5 | `GET` | `/cameras/:id` | Detailed metadata and stream parameters | **In Progress** | **Pending** | N/A | Single camera detail view |
| 6 | `PUT` | `/cameras/:id` | Update camera name, RTSP URI, resolution, zone | **In Progress** | **Pending** | Pipeline restart on RTSP update | Configuration edit form |
| 7 | `DELETE` | `/cameras/:id` | De-register camera and terminate AI pipelines | **In Progress** | **Pending** | Pipeline deallocation | Confirmation modal with safeguards |
| 8 | `GET` | `/cameras/:id/snapshot` | Fetch latest live video frame snapshot | **In Progress** | **Pending** | Frame grabber service | Used for thumbnail cards and alert previews |
| 9 | `GET` | `/alerts` | Paginated alert feed with multi-factor filters | **In Progress** | **Pending** | N/A | Alert table, severity badges, time range filter |
| 10 | `GET` | `/alerts/:id` | Inspect alert dossier, snapshot, bounding boxes | **In Progress** | **Pending** | Bounding box verification | Detail modal and evidence view |
| 11 | `PATCH` | `/alerts/:id/status` | Update alert triage (acknowledge, resolve, false alarm) | **In Progress** | **Pending** | N/A | Action buttons with optimistic SWR mutation |
| 12 | `GET` | `/incidents` | Paginated list of operational incident dossiers | **In Progress** | **Pending** | N/A | Incident management table and filtering |
| 13 | `POST` | `/incidents` | Create incident case linking alerts and cameras | **In Progress** | **Pending** | N/A | Incident creation wizard |
| 14 | `GET` | `/incidents/:id` | Full incident investigation file and timeline | **In Progress** | **Pending** | N/A | Timeline view with audit events |
| 15 | `PATCH` | `/incidents/:id` | Update incident status, severity, assigned user | **In Progress** | **Pending** | N/A | Status transition dropdown and assignee picker |
| 16 | `POST` | `/incidents/:id/events` | Append operator note or evidence to incident | **In Progress** | **Pending** | N/A | Quick note / event dispatch composer |
| 17 | `GET` | `/detections` | Historical AI inference telemetry records | **In Progress** | **Pending** | Telemetry archiver | Detections log with confidence score filters |
| 18 | `GET` | `/analytics/summary` | Dashboard KPI summary counters and top cameras | **In Progress** | **Pending** | Metric aggregation | Metric cards and breakdown charts |
| 19 | `GET` | `/analytics/trends` | Time-series detection volume aggregated by interval | **In Progress** | **Pending** | Metric aggregation | Recharts Area and Bar time series visualization |
| 20 | `GET` | `/settings` | Retrieve active system configuration and thresholds | **In Progress** | **Pending** | N/A | Settings configuration panel |
| 21 | `PUT` | `/settings` | Persist updated detection thresholds and webhooks | **In Progress** | **Pending** | Dynamic model config update | Admin privilege check enforced |

---

## 3. WebSocket Channel Implementation Status

Real-time streaming channels per `docs/websocket-protocol.md`:

| Channel / Message Type | Stream Direction | Purpose / Content | Frontend Status | Backend Status | AI Engine Status | Notes |
|------------------------|------------------|-------------------|-----------------|----------------|------------------|-------|
| `auth` Handshake | Client -> Server | JWT validation on connection via `?token=` query param | **In Progress** | **Pending** | N/A | Socket lifecycle managed in `useWebSocket` |
| `subscribe` / `unsubscribe` | Client -> Server | Pub/Sub channel management | **In Progress** | **Pending** | N/A | Dynamically subscribes based on active view |
| `alerts` | Server -> Client | Global real-time alert broadcasts with audio/visual flash | **In Progress** | **Pending** | **Pending** | Triggers browser notifications and audio cue |
| `detections` | Server -> Client | High-frequency raw AI detection coordinates & bounding boxes | **In Progress** | **Pending** | **Pending** | Canvas overlay on camera grid |
| `cameras:status` | Server -> Client | Online / offline / error state telemetry for all cameras | **In Progress** | **Pending** | **Pending** | Real-time status dot animation updates |
| `camera:<camera_id>` | Server -> Client | Scoped stream for single camera detail view | **In Progress** | **Pending** | **Pending** | Prevents receiving unneeded telemetry |
| `system` | Server -> Client | Platform announcements and AI engine health messages | **In Progress** | **Pending** | **Pending** | Toast notifications in header bar |
| `feed_frame` | Server -> Client | Real-time preview frames or thumbnail stream | **In Progress** | **Pending** | **Pending** | Fallback for non-WebRTC video preview |
| `ping` / `pong` | Bidirectional | 30s heartbeat liveness check with 10s timeout | **In Progress** | **Pending** | N/A | Auto-triggers reconnection backoff on drop |

---

## 4. Integration Test Status

| Test Suite | Scope & Verification Criteria | Frontend Mock/Client | Backend Suite | End-to-End (E2E) | Status |
|------------|--------------------------------|----------------------|---------------|------------------|--------|
| **IT-01: Authentication Flow** | Login validation, JWT storage, Bearer header injection, 401 handling, session expiry redirect | **In Progress** | **Pending** | **Pending** | **In Progress** |
| **IT-02: Camera Management** | Camera CRUD, RTSP URL validation, offline error state rendering, live snapshot fetch | **In Progress** | **Pending** | **Pending** | **In Progress** |
| **IT-03: Live Detection Streaming** | WebSocket connection, detection message parsing, bounding box normalization, canvas overlay alignment | **In Progress** | **Pending** | **Pending** | **In Progress** |
| **IT-04: Alert Triage Pipeline** | Alert ingestion via WebSocket, severity sorting, status transition (new -> ack -> resolved), optimistic update | **In Progress** | **Pending** | **Pending** | **In Progress** |
| **IT-05: Incident Escalation Workflow** | Incident creation from alert, adding timeline notes, updating assignee, status closure | **In Progress** | **Pending** | **Pending** | **In Progress** |
| **IT-06: Analytics Dashboard Aggregation** | Summary KPI calculation, type distribution pie chart, time-series hourly trends rendering with Recharts | **In Progress** | **Pending** | **Pending** | **In Progress** |
| **IT-07: Settings Persistence** | Threshold sliders, notification email/webhook updates, enabled detection toggles | **In Progress** | **Pending** | **Pending** | **In Progress** |
| **IT-08: WebSocket Resilience & Backoff** | Connection drop simulation, exponential backoff with jitter, channel re-subscription, missed alert sync | **In Progress** | **Pending** | **Pending** | **In Progress** |

---

## 5. Blocking Issues & Risk Register

| Risk / Issue ID | Category | Description | Impact | Mitigation Strategy | Owner | Status |
|-----------------|----------|-------------|--------|---------------------|-------|--------|
| **BLK-01** | Backend | Backend API server is not yet scaffolded; frontend requires live endpoints or strict contract fidelity | High | Strict adherence to `docs/api-contracts.yaml` so backend drop-in requires zero frontend changes | Backend Lead | **Pending** |
| **BLK-02** | Streaming | Low-latency video playback in web browser requires HLS/WebRTC or RTSP transcoding | High | Utilize snapshots (`/snapshot`) and WebSocket `feed_frame` previews as resilient baseline while WebRTC gateway is configured | AI / Streaming Lead | **Pending** |
| **BLK-03** | AI Engine | Bounding box coordinates must match coordinate system (normalized `0.0` - `1.0` vs absolute pixels) | Medium | Contract explicitly defines normalized float values `0.0` to `1.0` in `BoundingBox` schema | AI Engine Lead | **Pending** |
| **BLK-04** | Security | WebSocket authentication must handle expired tokens gracefully without reconnect loops | Medium | Protocol defines Close Code `4001` triggering direct redirect to login instead of backoff retry | Security Lead | **Pending** |
