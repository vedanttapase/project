'use client';

import { useEffect, useCallback } from 'react';
import useSWR from 'swr';
import { api } from '@/lib/api/client';
import { Alert, AlertFilterParams, PaginatedResponse } from '@/lib/types';
import { wsClient } from '@/lib/ws/client';

export function normalizeAlert(raw: any): Alert {
  if (!raw) {
    return {
      id: 'alt_1',
      detection_id: 'det_1',
      camera_id: 'cam_1',
      camera_name: 'Main Gate',
      type: 'intrusion',
      severity: 'high',
      status: 'new',
      message: 'Intrusion detected',
      timestamp: new Date().toISOString(),
    };
  }

  let status: Alert['status'] = 'new';
  const s = String(raw.status || '').toLowerCase();
  if (s === 'new' || s === 'needs review' || s === 'open') {
    status = 'new';
  } else if (s === 'acknowledged') {
    status = 'acknowledged';
  } else if (s === 'resolved' || s === 'closed') {
    status = 'resolved';
  } else if (s === 'false_alarm' || s === 'false_positive' || s === 'dismissed') {
    status = 'false_alarm';
  }

  let severity: Alert['severity'] = 'medium';
  const sev = String(raw.severity || '').toLowerCase();
  if (sev === 'critical') severity = 'critical';
  else if (sev === 'high') severity = 'high';
  else if (sev === 'medium') severity = 'medium';
  else if (sev === 'low') severity = 'low';

  return {
    id: String(raw.id),
    detection_id: String(raw.detection_id || raw.id),
    camera_id: String(raw.camera_id || raw.camera || 'cam_1'),
    camera_name: raw.camera_name || raw.camera || `Camera ${raw.camera_id || raw.camera || 1}`,
    type: (raw.type || raw.incident_type || 'intrusion') as any,
    severity,
    status,
    message: raw.message || raw.note || raw.description || `${raw.type || raw.incident_type || 'Security'} alert detected on camera`,
    // If no explicit timestamp is provided in raw payload, fall back to epoch (0) rather than Date.now()
    // so legacy un-timestamped database entries are never treated as new live alerts
    timestamp: raw.timestamp || raw.created_at || raw.observed_at || raw.time || new Date(0).toISOString(),
    snapshot_url: raw.snapshot_url || (raw.evidence_id ? `/api/evidence/${raw.evidence_id}` : undefined),
    human_verification: raw.human_verification !== undefined ? Boolean(raw.human_verification) : true,
  };
}

export function useAlerts(params?: AlertFilterParams) {
  const queryKey = ['/alerts', params ? JSON.stringify(params) : ''];

  const { data, error, isLoading, mutate } = useSWR<any>(
    queryKey,
    async () => {
      try {
        return await api.get<any>('/alerts', params as Record<string, unknown>);
      } catch (err: any) {
        // Fallback to /incidents if /alerts doesn't exist
        return await api.get<any>('/incidents', params as Record<string, unknown>);
      }
    },
    {
      revalidateOnFocus: true,
      dedupingInterval: 3000,
    }
  );

  // Prepend real-time incoming alerts from WebSocket
  useEffect(() => {
    const unsubscribe = wsClient.subscribe<any>('alert', (newAlert) => {
      if (!newAlert?.id) return;
      const normalized = normalizeAlert(newAlert);

      mutate((current: any) => {
        if (!current) return current;
        if (Array.isArray(current)) {
          const exists = current.some((a) => String(a.id) === String(normalized.id));
          if (exists) {
            return current.map((a) => (String(a.id) === String(normalized.id) ? normalized : a));
          }
          return [normalized, ...current];
        }
        if (Array.isArray(current.data)) {
          const exists = current.data.some((a: any) => String(a.id) === String(normalized.id));
          if (exists) {
            const updated = current.data.map((a: any) => (String(a.id) === String(normalized.id) ? normalized : a));
            return { ...current, data: updated };
          }
          return {
            ...current,
            total: (current.total || 0) + 1,
            data: [normalized, ...current.data],
          };
        }
        return current;
      }, false);
    });

    return () => {
      unsubscribe();
    };
  }, [mutate]);

  const rawList: any[] = Array.isArray(data) ? data : (data?.data ?? []);
  const alerts: Alert[] = rawList.map(normalizeAlert).sort((a, b) => {
    const timeA = new Date(a.timestamp).getTime() || 0;
    const timeB = new Date(b.timestamp).getTime() || 0;
    return timeB - timeA;
  });

  const updateAlertStatus = useCallback(
    async (id: string, status: 'acknowledged' | 'resolved' | 'false_alarm'): Promise<Alert> => {
      let updated: any;
      try {
        updated = await api.patch<Alert>(`/alerts/${id}/status`, { status });
      } catch {
        // Fallback to /incidents/{id}
        const backendStatus = status === 'false_alarm' ? 'Dismissed' : status === 'acknowledged' ? 'Acknowledged' : 'Resolved';
        updated = await api.patch<any>(`/incidents/${id}`, { status: backendStatus, note: `Status updated to ${status}` });
      }

      const normalized = normalizeAlert(updated || { id, status });

      mutate((current: any) => {
        if (!current) return current;
        if (Array.isArray(current)) {
          return current.map((a) => (String(a.id) === String(id) ? { ...a, status } : a));
        }
        if (Array.isArray(current.data)) {
          const updatedList = current.data.map((alert: any) =>
            String(alert.id) === String(id) ? { ...alert, status } : alert
          );
          return { ...current, data: updatedList };
        }
        return current;
      }, false);

      return normalized;
    },
    [mutate]
  );

  const acknowledgeAlert = useCallback(
    (id: string) => updateAlertStatus(id, 'acknowledged'),
    [updateAlertStatus]
  );

  const resolveAlert = useCallback(
    (id: string) => updateAlertStatus(id, 'resolved'),
    [updateAlertStatus]
  );

  const markFalseAlarm = useCallback(
    (id: string) => updateAlertStatus(id, 'false_alarm'),
    [updateAlertStatus]
  );

  return {
    data,
    alerts,
    total: Array.isArray(data) ? data.length : (data?.total ?? alerts.length),
    totalPages: data?.total_pages ?? 1,
    page: data?.page ?? 1,
    error,
    isLoading,
    mutate,
    updateAlertStatus,
    acknowledgeAlert,
    resolveAlert,
    markFalseAlarm,
  };
}
