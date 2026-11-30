# SURAKSHA NETRA — Shared Engineering Context

## Project Root
`./`

## Frontend Root
`./frontend`All frontend source files go under `frontend/src/`.

## Import Alias
`@/*` maps to `frontend/src/*`

## TypeScript Types (canonical)

```typescript
// ===== Core Entity Types =====

export interface User {
  id: string;
  email: string;
  name: string;
  role: 'admin' | 'operator' | 'viewer';
  avatar?: string;
}

export interface Camera {
  id: string;
  name: string;
  location: string;
  rtsp_url: string;
  status: 'online' | 'offline' | 'error';
  resolution: string;
  fps: number;
  zone_id?: string;
  created_at: string;
  updated_at: string;
}

export interface Zone {
  id: string;
  name: string;
  description?: string;
  camera_ids: string[];
}

export type DetectionType = 'intrusion' | 'fire' | 'weapon' | 'crowd' | 'vandalism' | 'loitering' | 'abandoned_object';

export interface Detection {
  id: string;
  camera_id: string;
  type: DetectionType;
  confidence: number;
  bounding_box: { x: number; y: number; width: number; height: number };
  timestamp: string;
  snapshot_url?: string;
}

export type AlertSeverity = 'critical' | 'high' | 'medium' | 'low';
export type AlertStatus = 'new' | 'acknowledged' | 'resolved' | 'false_alarm';

export interface Alert {
  id: string;
  detection_id: string;
  camera_id: string;
  camera_name: string;
  type: DetectionType;
  severity: AlertSeverity;
  status: AlertStatus;
  message: string;
  timestamp: string;
  snapshot_url?: string;
}

export type IncidentStatus = 'open' | 'investigating' | 'resolved' | 'closed';

export interface IncidentEvent {
  id: string;
  type: 'detection' | 'alert' | 'note' | 'status_change' | 'assignment';
  description: string;
  timestamp: string;
  user?: string;
}

export interface Incident {
  id: string;
  title: string;
  description: string;
  alert_ids: string[];
  camera_ids: string[];
  status: IncidentStatus;
  severity: AlertSeverity;
  assigned_to?: string;
  created_at: string;
  updated_at: string;
  timeline: IncidentEvent[];
}

export interface AnalyticsSummary {
  total_cameras: number;
  active_cameras: number;
  total_detections_today: number;
  total_alerts_today: number;
  detection_by_type: Record<string, number>;
  alerts_by_severity: Record<string, number>;
  hourly_detections: { hour: string; count: number }[];
  top_cameras: { camera_id: string; camera_name: string; detection_count: number }[];
}

export interface SystemSettings {
  alert_retention_days: number;
  detection_confidence_threshold: number;
  auto_acknowledge_timeout: number;
  notification_email: string;
  notification_webhook?: string;
  enabled_detections: DetectionType[];
}

// ===== API Response Wrappers =====

export interface ApiResponse<T> {
  data: T;
  message?: string;
}

export interface PaginatedResponse<T> {
  data: T[];
  total: number;
  page: number;
  per_page: number;
  total_pages: number;
}

// ===== WebSocket =====

export type WsMessageType = 'detection' | 'alert' | 'camera_status' | 'system' | 'feed_frame';

export interface WsMessage<T = unknown> {
  type: WsMessageType;
  payload: T;
  timestamp: string;
}
```

## API Client Import

```typescript
import { api } from '@/lib/api/client';
```

The `api` object provides:
- `api.get<T>(path, params?)` — GET with optional query params
- `api.post<T>(path, body)` — POST
- `api.put<T>(path, body)` — PUT
- `api.patch<T>(path, body)` — PATCH
- `api.delete(path)` — DELETE

## Hooks Import

```typescript
import { useAuth } from '@/lib/hooks/use-auth';
import { useCameras, useCamera } from '@/lib/hooks/use-cameras';
import { useAlerts } from '@/lib/hooks/use-alerts';
import { useIncidents, useIncident } from '@/lib/hooks/use-incidents';
import { useAnalytics } from '@/lib/hooks/use-analytics';
import { useWebSocket } from '@/lib/hooks/use-websocket';
```

Each hook returns `{ data, error, isLoading, mutate }` (SWR pattern).

## UI Components Import

All UI primitives are in `@/components/ui/`:
```typescript
import { Button } from '@/components/ui/button';
import { Card, CardHeader, CardTitle, CardContent, CardFooter } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Input } from '@/components/ui/input';
import { Select } from '@/components/ui/select';
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from '@/components/ui/table';
import { Modal } from '@/components/ui/modal';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs';
```

## Layout Components Import

```typescript
import { Sidebar } from '@/components/layout/sidebar';
import { Header } from '@/components/layout/header';
import { PageContainer } from '@/components/layout/page-container';
```

`PageContainer` wraps page content with consistent padding and max-width. Usage:
```tsx
<PageContainer title="Page Title" description="Optional description">
  {children}
</PageContainer>
```

## Utility Import

```typescript
import { cn } from '@/lib/utils';
```

`cn(...classes)` merges Tailwind classes using clsx + tailwind-merge.

## Design System — Dark Surveillance Theme

ALWAYS use dark theme. This is a surveillance operations center UI.

### Colors (Tailwind classes)
| Role | Background | Text | Border |
|------|-----------|------|--------|
| Page bg | `bg-gray-950` | — | — |
| Card/Surface | `bg-gray-900` | — | `border-gray-800` |
| Elevated | `bg-gray-800` | — | `border-gray-700` |
| Input | `bg-gray-800` | `text-white` | `border-gray-700` |
| Text primary | — | `text-white` | — |
| Text secondary | — | `text-gray-400` | — |
| Text muted | — | `text-gray-500` | — |
| Accent/Primary | `bg-blue-600` | `text-blue-400` | `border-blue-500` |
| Danger/Critical | `bg-red-600` | `text-red-400` | `border-red-500` |
| Warning/High | `bg-amber-600` | `text-amber-400` | `border-amber-500` |
| Success/Online | `bg-emerald-600` | `text-emerald-400` | `border-emerald-500` |
| Info/Medium | `bg-sky-600` | `text-sky-400` | `border-sky-500` |

### Severity Colors
- `critical` → red (`bg-red-600/20 text-red-400 border-red-500/30`)
- `high` → amber (`bg-amber-600/20 text-amber-400 border-amber-500/30`)
- `medium` → sky (`bg-sky-600/20 text-sky-400 border-sky-500/30`)
- `low` → gray (`bg-gray-600/20 text-gray-400 border-gray-500/30`)

### Status Colors
- `online` / `new` → emerald
- `offline` / `resolved` → gray
- `error` / `critical` → red
- `acknowledged` / `investigating` → amber

### Typography
- Headings: `font-semibold text-white`
- Body: `text-gray-300`
- Labels: `text-sm text-gray-400`
- Mono data: `font-mono text-sm`

### Spacing
- Page padding: `p-6`
- Card padding: `p-4` or `p-6`
- Grid gap: `gap-4` or `gap-6`
- Section gap: `space-y-6`

### Animations
- Use `animate-pulse` for live indicators
- Use `transition-colors duration-200` for hover states
- Live feed badge: small green dot with `animate-pulse`

## Icon Library
Use `lucide-react`. Import icons by name:
```typescript
import { Camera, Shield, Bell, Activity, Settings, BarChart3, AlertTriangle, Eye, Plus, Search, Filter, ChevronRight, X, Check, Clock, MapPin, Video, Wifi, WifiOff } from 'lucide-react';
```

## Charts
Use `recharts` for analytics charts:
```typescript
import { LineChart, Line, BarChart, Bar, PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Area, AreaChart } from 'recharts';
```

Chart theme: dark background, gray grid lines, blue/red/amber data colors.

## API Endpoints (for frontend consumption)

Base URL: `NEXT_PUBLIC_API_URL` env var, default `http://localhost:8000/api/v1`

| Method | Path | Description |
|--------|------|-------------|
| POST | `/auth/login` | Login, returns JWT |
| GET | `/auth/me` | Current user |
| GET | `/cameras` | List cameras (paginated) |
| POST | `/cameras` | Create camera |
| GET | `/cameras/:id` | Camera detail |
| PUT | `/cameras/:id` | Update camera |
| DELETE | `/cameras/:id` | Delete camera |
| GET | `/cameras/:id/snapshot` | Current frame |
| GET | `/alerts` | List alerts (paginated, filterable) |
| GET | `/alerts/:id` | Alert detail |
| PATCH | `/alerts/:id/status` | Update alert status |
| GET | `/incidents` | List incidents (paginated) |
| POST | `/incidents` | Create incident |
| GET | `/incidents/:id` | Incident detail |
| PATCH | `/incidents/:id` | Update incident |
| POST | `/incidents/:id/events` | Add event to timeline |
| GET | `/detections` | List detections (paginated) |
| GET | `/analytics/summary` | Analytics summary |
| GET | `/analytics/trends` | Detection trends over time |
| GET | `/settings` | System settings |
| PUT | `/settings` | Update settings |

Query params for list endpoints: `page`, `per_page`, `status`, `severity`, `type`, `camera_id`, `from`, `to`, `search`

## WebSocket
Endpoint: `NEXT_PUBLIC_WS_URL` env var, default `ws://localhost:8000/ws`

Message format:
```json
{"type": "detection", "payload": {Detection object}, "timestamp": "ISO8601"}
{"type": "alert", "payload": {Alert object}, "timestamp": "ISO8601"}
{"type": "camera_status", "payload": {"camera_id": "...", "status": "online|offline|error"}, "timestamp": "ISO8601"}
```

## Rules
- All pages are client components (`'use client'`) since they use hooks/state
- Use SWR for all data fetching
- Show proper loading skeletons (animated pulse divs)
- Show proper error states with retry buttons
- Show empty states with helpful messages
- NO fake data, NO placeholder data, NO mock responses
- All data comes from API calls
- Handle network errors gracefully
