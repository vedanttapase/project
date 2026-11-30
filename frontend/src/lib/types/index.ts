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
  human_verification?: boolean;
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
  human_verification?: boolean;
}

export interface ModelDetail {
  name: string;
  mode?: string;
  type?: string;
  status: string;
  readiness?: string;
  inference_mode?: string;
  transformer_available?: boolean;
  note?: string;
  active?: boolean;
  loaded?: boolean;
  is_trained?: boolean;
  model?: string;
  model_type?: string;
  window_size?: number;
  fallback?: string;
  human_verification_mandated?: boolean;
}

export interface ModelHealthStatuses {
  yolov8: 'Loading' | 'Ready' | 'Failed' | string;
  bytetrack: 'Active' | 'Inactive' | string;
  pose_estimation: 'Enabled' | 'Disabled' | 'Failed' | string;
  videomae: 'Transformer Active' | 'Optical Flow Fallback' | 'Unavailable' | string;
  xgboost: 'Loaded' | 'Experimental' | 'Unavailable' | string;
  risk_engine: 'Active' | 'Degraded' | 'Unavailable' | string;
}

export interface SystemHealth {
  status: string;
  database: boolean;
  detector_module: boolean;
  camera_secret_configured?: boolean;
  websocket_clients?: number;
  risk_model_trained: boolean;
  risk_model_type: string;
  risk_model_name?: string;
  videomae_status?: string;
  videomae_mode?: string;
  videomae_transformer_available?: boolean;
  person_detector?: string;
  human_verification_mandated?: boolean;
  yolov8_status?: 'Loading' | 'Ready' | 'Failed' | string;
  bytetrack_status?: 'Active' | 'Inactive' | string;
  pose_status?: 'Enabled' | 'Disabled' | 'Failed' | string;
  videomae_component_status?: 'Transformer Active' | 'Optical Flow Fallback' | 'Unavailable' | string;
  xgboost_status?: 'Loaded' | 'Experimental' | 'Unavailable' | string;
  risk_engine_component_status?: 'Active' | 'Degraded' | 'Unavailable' | string;
  model_health?: ModelHealthStatuses;
  metrics?: {
    latency_ms: number;
    fps: number;
    contributing_models: string[];
  };
  contributing_models?: string[];
  latency_ms?: number;
  fps?: number;
  models?: {
    videomae: ModelDetail;
    risk_engine: ModelDetail;
    person_detector: ModelDetail;
    pose_estimator?: ModelDetail;
  };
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

// ===== Query / Filter Types =====

export interface PaginationParams {
  page?: number;
  per_page?: number;
  search?: string;
}

export interface CameraFilterParams extends PaginationParams {
  status?: 'online' | 'offline' | 'error';
  zone_id?: string;
}

export interface AlertFilterParams extends PaginationParams {
  status?: AlertStatus;
  severity?: AlertSeverity;
  type?: DetectionType;
  camera_id?: string;
  from?: string;
  to?: string;
}

export interface IncidentFilterParams extends PaginationParams {
  status?: IncidentStatus;
  severity?: AlertSeverity;
  assigned_to?: string;
}

export interface DetectionFilterParams extends PaginationParams {
  camera_id?: string;
  type?: DetectionType;
  from?: string;
  to?: string;
}
