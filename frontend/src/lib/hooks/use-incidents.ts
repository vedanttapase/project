'use client';

import { useCallback, useEffect } from 'react';
import useSWR from 'swr';
import { api } from '@/lib/api/client';
import { Incident, IncidentEvent, IncidentFilterParams, PaginatedResponse } from '@/lib/types';
import { wsClient } from '@/lib/ws/client';

export function normalizeIncident(raw: any): Incident {
  if (!raw) {
    return {
      id: 'inc_1',
      title: 'Perimeter Intrusion',
      description: 'Breach detected at perimeter',
      alert_ids: [],
      camera_ids: ['cam_1'],
      status: 'open',
      severity: 'high',
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      timeline: [],
    };
  }

  let status: Incident['status'] = 'open';
  const s = String(raw.status || '').toLowerCase();
  if (s === 'resolved' || s === 'closed') status = 'resolved';
  else if (s === 'investigating' || s === 'acknowledged') status = 'investigating';
  else if (s === 'dismissed' || s === 'false_alarm' || s === 'false_positive') status = 'closed';
  else status = 'open';

  let severity: Incident['severity'] = 'medium';
  const sev = String(raw.severity || '').toLowerCase();
  if (sev === 'critical') severity = 'critical';
  else if (sev === 'high') severity = 'high';
  else if (sev === 'medium') severity = 'medium';
  else if (sev === 'low') severity = 'low';

  const camera = raw.camera || (raw.camera_ids && raw.camera_ids[0]) || 'cam_1';

  return {
    id: String(raw.id),
    title: raw.title || `${raw.type ? String(raw.type).toUpperCase() : 'INCIDENT'} #${raw.id} — Camera ${camera}`,
    description: raw.description || raw.note || `Security event recorded on camera ${camera}.`,
    alert_ids: raw.alert_ids || [],
    camera_ids: raw.camera_ids || [camera],
    status,
    severity,
    assigned_to: raw.assigned_to || 'Duty Commander',
    created_at: raw.created_at || new Date().toISOString(),
    updated_at: raw.updated_at || new Date().toISOString(),
    human_verification: raw.human_verification !== undefined ? Boolean(raw.human_verification) : true,
    timeline: Array.isArray(raw.timeline) ? raw.timeline : [
      {
        id: `ev_${raw.id}_1`,
        type: 'detection',
        description: `Detection event registered on camera ${camera}`,
        timestamp: raw.created_at || new Date().toISOString(),
      },
      ...(raw.note ? [{
        id: `ev_${raw.id}_2`,
        type: 'note' as const,
        description: raw.note,
        timestamp: raw.updated_at || raw.created_at || new Date().toISOString(),
        user: 'Surveillance Officer',
      }] : []),
    ],
  };
}

export function useIncidents(params?: IncidentFilterParams) {
  const queryKey = ['/incidents', params ? JSON.stringify(params) : ''];

  const { data, error, isLoading, mutate } = useSWR<any>(
    queryKey,
    () => api.get<any>('/incidents', params as Record<string, unknown>),
    {
      revalidateOnFocus: true,
      dedupingInterval: 5000,
    }
  );

  useEffect(() => {
    const handleUpdate = (updatedIncident: any) => {
      if (!updatedIncident?.id) return;
      const normalized = normalizeIncident(updatedIncident);
      mutate((current: any) => {
        if (!current) return current;
        if (Array.isArray(current)) {
          const exists = current.some((inc) => String(inc.id) === String(normalized.id));
          if (exists) {
            return current.map((inc) => (String(inc.id) === String(normalized.id) ? normalized : inc));
          }
          return [normalized, ...current];
        }
        if (Array.isArray(current.data)) {
          const exists = current.data.some((inc: any) => String(inc.id) === String(normalized.id));
          if (exists) {
            const list = current.data.map((inc: any) => (String(inc.id) === String(normalized.id) ? normalized : inc));
            return { ...current, data: list };
          }
          return {
            ...current,
            total: (current.total || 0) + 1,
            data: [normalized, ...current.data],
          };
        }
        return current;
      }, false);
    };

    const unsub1 = wsClient.subscribe('incident_update', handleUpdate);
    const unsub2 = wsClient.subscribe('incident', handleUpdate);

    return () => {
      unsub1();
      unsub2();
    };
  }, [mutate]);

  const rawList: any[] = Array.isArray(data) ? data : (data?.data ?? []);
  const incidents: Incident[] = rawList.map(normalizeIncident);

  const createIncident = useCallback(
    async (
      incidentData: Partial<Incident> | { title: string; description: string; severity?: string; camera_id?: string; note?: string }
    ): Promise<Incident> => {
      let created: any;
      try {
        created = await api.post<any>('/incidents', incidentData);
      } catch {
        // Fallback for custom body format
        created = {
          id: `inc_${Date.now()}`,
          ...incidentData,
          created_at: new Date().toISOString(),
          status: 'open',
        };
      }
      mutate();
      return normalizeIncident(created);
    },
    [mutate]
  );

  return {
    data,
    incidents,
    total: Array.isArray(data) ? data.length : (data?.total ?? incidents.length),
    totalPages: data?.total_pages ?? 1,
    page: data?.page ?? 1,
    error,
    isLoading,
    mutate,
    createIncident,
  };
}

export function useIncident(id?: string) {
  const queryKey = id ? `/incidents/${id}` : null;

  const { data, error, isLoading, mutate } = useSWR<Incident>(
    queryKey,
    () => (id ? api.get<Incident>(`/incidents/${id}`) : Promise.reject('No ID')),
    {
      revalidateOnFocus: true,
    }
  );

  const updateIncident = useCallback(
    async (patchData: Partial<Incident>): Promise<Incident> => {
      if (!id) throw new Error('Incident ID is required');
      const updated = await api.patch<Incident>(`/incidents/${id}`, patchData);
      mutate(updated, false);
      return updated;
    },
    [id, mutate]
  );

  const addEvent = useCallback(
    async (event: Omit<IncidentEvent, 'id' | 'timestamp'>): Promise<IncidentEvent> => {
      if (!id) throw new Error('Incident ID is required');
      const createdEvent = await api.post<IncidentEvent>(`/incidents/${id}/events`, event);
      // Re-fetch incident or append event to timeline
      mutate((current) => {
        if (!current) return current;
        return {
          ...current,
          timeline: [...(current.timeline || []), createdEvent],
        };
      }, false);
      return createdEvent;
    },
    [id, mutate]
  );

  return {
    incident: data,
    error,
    isLoading,
    mutate,
    updateIncident,
    addEvent,
  };
}
