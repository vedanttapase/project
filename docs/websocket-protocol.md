# SURAKSHA NETRA — WebSocket Protocol Specification

## 1. Overview & Architecture

SURAKSHA NETRA employs a high-throughput, low-latency WebSocket communication channel designed for command-and-control surveillance operations. This connection streams real-time AI detections, prioritized security alerts, camera health telemetry, live feed frame overlays, and critical system notifications to operator consoles and dashboard clients.

```mermaid
sequenceDiagram
    autonumber
    participant Client as Frontend Client (SWR/useWebSocket)
    participant Gateway as Backend Gateway (WebSocket Server)
    participant AI as AI Inference Engine / Event Bus

    Client->>Gateway: Connect `ws://localhost:8000/ws?token=<JWT>`
    Gateway->>Gateway: Validate JWT & Claims
    alt Invalid or Expired Token
        Gateway-->>Client: Close Connection (Code 4001 / 1008)
    else Authorized
        Gateway-->>Client: Connection Ack & System State (`system`)
        Client->>Gateway: Subscribe to Channels (`subscribe`)
        Gateway-->>Client: Subscription Confirmed
        loop Stream Events
            AI->>Gateway: Ingest AI Detections / Alerts
            Gateway-->>Client: Broadcast event (`detection` / `alert` / `camera_status`)
        end
        loop Heartbeat Interval (30s)
            Client->>Gateway: Ping `{"type": "ping", ...}`
            Gateway-->>Client: Pong `{"type": "pong", ...}`
        end
    end
```

---

## 2. Connection & Authentication

### 2.1 Connection Endpoints
- **Development URL:** `ws://localhost:8000/ws` (via `NEXT_PUBLIC_WS_URL`)
- **Production URL:** `wss://api.suraksha-netra.gov.in/ws`

### 2.2 Authentication Handshake
Clients must provide a valid JWT bearer token. Authentication is established during the initial WebSocket HTTP upgrade handshake via query parameter:

```http
GET /ws?token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9... HTTP/1.1
Host: localhost:8000
Upgrade: websocket
Connection: Upgrade
Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==
Sec-WebSocket-Version: 13
```

#### Protocol Rules:
1. **Missing Token:** If the `token` query param is absent, the connection is rejected immediately with HTTP `401 Unauthorized` before protocol upgrade.
2. **Expired / Invalid Token:** If the token signature is invalid or expired, the server terminates the connection with WebSocket Close Code `4001 (Unauthorized / Token Expired)`.
3. **Role Validation:** Users with `viewer` role can subscribe to feeds and alerts, but cannot receive administrative control streams.

---

## 3. Message Framing & Envelope

All messages transmitted across the socket must be UTF-8 encoded JSON objects adhering to the canonical `WsMessage<T>` interface:

```typescript
export type WsMessageType = 
  | 'detection' 
  | 'alert' 
  | 'camera_status' 
  | 'system' 
  | 'feed_frame'
  | 'subscribe'
  | 'unsubscribe'
  | 'subscription_ack'
  | 'ping'
  | 'pong'
  | 'error';

export interface WsMessage<T = unknown> {
  type: WsMessageType;
  payload: T;
  timestamp: string; // ISO 8601 UTC timestamp
}
```

---

## 4. Message Types & Schemas

### 4.1 AI Detection (`detection`)
Emitted by the server whenever computer vision inference models (YOLO / TensorRT) detect objects of interest on any active camera stream.

#### Payload Schema:
```json
{
  "type": "detection",
  "payload": {
    "id": "det_20261029_094512",
    "camera_id": "cam_north_01",
    "type": "intrusion",
    "confidence": 0.942,
    "bounding_box": {
      "x": 0.324,
      "y": 0.418,
      "width": 0.155,
      "height": 0.382
    },
    "timestamp": "2026-10-29T07:12:30.142Z",
    "snapshot_url": "https://storage.suraksha-netra.in/snapshots/det_20261029_094512.jpg"
  },
  "timestamp": "2026-10-29T07:12:30.150Z"
}
```

- `type`: One of `'intrusion' | 'fire' | 'weapon' | 'crowd' | 'vandalism' | 'loitering' | 'abandoned_object'`.
- `bounding_box`: Normalized floating coordinates (`0.0` to `1.0`) relative to frame dimensions.

---

### 4.2 Security Alert (`alert`)
Emitted when a detection or aggregate rule triggers an operational security threshold requiring operator attention.

#### Payload Schema:
```json
{
  "type": "alert",
  "payload": {
    "id": "alt_78201",
    "detection_id": "det_20261029_094512",
    "camera_id": "cam_north_01",
    "camera_name": "Main Perimeter Gate North",
    "type": "intrusion",
    "severity": "critical",
    "status": "new",
    "message": "Critical boundary fence intrusion detected at Main Gate",
    "timestamp": "2026-10-29T07:12:31.020Z",
    "snapshot_url": "https://storage.suraksha-netra.in/snapshots/det_20261029_094512.jpg"
  },
  "timestamp": "2026-10-29T07:12:31.025Z"
}
```

- `severity`: `'critical' | 'high' | 'medium' | 'low'`
- `status`: `'new' | 'acknowledged' | 'resolved' | 'false_alarm'`

---

### 4.3 Camera Status Telemetry (`camera_status`)
Emitted whenever an edge camera or RTSP stream connects, drops, reconnects, or throws an encoder error.

#### Payload Schema:
```json
{
  "type": "camera_status",
  "payload": {
    "camera_id": "cam_north_01",
    "status": "online",
    "fps": 30,
    "resolution": "1920x1080",
    "bitrate_kbps": 4096,
    "last_seen": "2026-10-29T07:12:30Z"
  },
  "timestamp": "2026-10-29T07:12:30.500Z"
}
```

- `status`: `'online' | 'offline' | 'error'`

---

### 4.4 System Message (`system`)
Broadcasts platform-level status, node health, configuration updates, or maintenance advisories.

#### Payload Schema:
```json
{
  "type": "system",
  "payload": {
    "event": "ai_engine_ready",
    "message": "AI Inference Node 02 (GPU cluster) online with models v2.4",
    "details": {
      "active_models": ["yolov10-intrusion", "weapon-det-v3", "fire-flame-v1"],
      "gpu_memory_used_pct": 42.5
    }
  },
  "timestamp": "2026-10-29T07:00:00.000Z"
}
```

---

### 4.5 Feed Frame Stream (`feed_frame`)
Carries lightweight frame metadata, thumbnail snapshots, or low-bandwidth preview keyframes for live grid previews.

#### Payload Schema:
```json
{
  "type": "feed_frame",
  "payload": {
    "camera_id": "cam_north_01",
    "frame_number": 45120,
    "timestamp": "2026-10-29T07:12:30.100Z",
    "active_detections_count": 1,
    "preview_base64": "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCA..."
  },
  "timestamp": "2026-10-29T07:12:30.120Z"
}
```

---

## 5. Channel Subscription Model

Clients subscribe to specific channels to prevent network flooding and filter events relevant to the current user view (e.g. specific camera view vs. global command center).

### 5.1 Available Channels
| Channel Identifier | Description |
|--------------------|-------------|
| `alerts` | All system alerts across all zones and cameras |
| `detections` | Real-time raw AI detections across all cameras |
| `cameras:status` | Operational status updates for all registered cameras |
| `camera:<camera_id>` | Scoped stream for a specific camera (detections, frames, telemetry) |
| `zone:<zone_id>` | Scoped stream for all cameras within a physical zone |
| `system` | Global operational announcements and server metrics |

### 5.2 Subscription Request (Client -> Server)
```json
{
  "type": "subscribe",
  "payload": {
    "channels": [
      "alerts",
      "cameras:status",
      "camera:cam_north_01"
    ]
  },
  "timestamp": "2026-10-29T07:12:00.000Z"
}
```

### 5.3 Subscription Acknowledgement (Server -> Client)
```json
{
  "type": "subscription_ack",
  "payload": {
    "subscribed": [
      "alerts",
      "cameras:status",
      "camera:cam_north_01"
    ],
    "current_subscriptions": [
      "alerts",
      "cameras:status",
      "camera:cam_north_01"
    ]
  },
  "timestamp": "2026-10-29T07:12:00.050Z"
}
```

### 5.4 Unsubscribe Request (Client -> Server)
```json
{
  "type": "unsubscribe",
  "payload": {
    "channels": [
      "camera:cam_north_01"
    ]
  },
  "timestamp": "2026-10-29T07:15:00.000Z"
}
```

---

## 6. Heartbeat & Liveness (Ping-Pong)

To detect half-open TCP connections across proxies, NATs, and firewalls, a bidirectional heartbeat is maintained.

```mermaid
sequenceDiagram
    participant Client
    participant Server

    Note over Client,Server: Connection Active
    loop Every 30 seconds
        Client->>Server: {"type": "ping", "payload": {}, "timestamp": "..."}
        Server-->>Client: {"type": "pong", "payload": {}, "timestamp": "..."}
    end
    Note over Client,Server: If no Pong received within 10s timeout:
    Client->>Client: Terminate connection & trigger Reconnection Backoff
```

### 6.1 Ping Frame (Client -> Server)
```json
{
  "type": "ping",
  "payload": {},
  "timestamp": "2026-10-29T07:13:00.000Z"
}
```

### 6.2 Pong Frame (Server -> Client)
```json
{
  "type": "pong",
  "payload": {},
  "timestamp": "2026-10-29T07:13:00.002Z"
}
```

- **Ping Interval:** 30 seconds
- **Pong Timeout:** 10 seconds. If a pong is not received within 10 seconds of issuing a ping, the client forcibly terminates the socket and enters the reconnection loop.

---

## 7. Reconnection Strategy & Resiliency

Clients must implement **Exponential Backoff with Full Jitter** to protect the backend from connection storms during restarts.

### 7.1 Algorithm Parameters
| Parameter | Value | Description |
|-----------|-------|-------------|
| Initial Backoff (`t0`) | `1,000 ms` | Initial retry delay |
| Backoff Factor (`multiplier`) | `1.5` | Exponential scale factor |
| Maximum Backoff (`max_delay`) | `30,000 ms` | Delay ceiling |
| Jitter Range | `± 20%` | Randomization window to distribute load |
| Max Consecutive Attempts | `10` | After which user is alerted with connection banner |

### 7.2 Delay Calculation
$$\text{delay}_n = \min(\text{max\_delay}, \, t_0 \times \text{multiplier}^n) \times (1 + \text{uniform}(-0.2, 0.2))$$

### 7.3 State Resynchronization After Reconnect
When a dropped connection is restored:
1. Re-authenticate using the current non-expired JWT.
2. Re-emit `subscribe` frames for all previously active channels.
3. Query REST endpoints to reconcile missed events during disconnection:
   - `GET /alerts?from=<last_received_alert_timestamp>&status=new`
   - `GET /cameras` to update current camera status indicators.

---

## 8. Error Handling & Close Codes

### 8.1 In-Band Error Message
If an action fails without requiring connection termination, an `error` frame is sent:

```json
{
  "type": "error",
  "payload": {
    "code": "ERR_INVALID_CHANNEL",
    "message": "Requested channel 'camera:cam_invalid_99' does not exist",
    "details": {
      "channel": "camera:cam_invalid_99"
    }
  },
  "timestamp": "2026-10-29T07:12:00.100Z"
}
```

### 8.2 WebSocket Close Codes
| Close Code | Description | Client Action |
|------------|-------------|---------------|
| `1000` | Normal Closure | Clean disconnect; do not reconnect. |
| `1001` | Going Away | Server restart; enter normal reconnection backoff. |
| `1008` | Policy Violation / Invalid Auth | Do NOT retry. Clear token and redirect to `/login`. |
| `1011` | Server Internal Error | Retry with exponential backoff. |
| `4001` | Token Expired | Request refreshed JWT or prompt operator login. |
| `4003` | Forbidden / Access Denied | Do not retry without revised authorization. |
| `4029` | Rate Limit Exceeded | Back off for at least 60 seconds. |
