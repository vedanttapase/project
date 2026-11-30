'use client';

import { useEffect, useCallback } from 'react';
import useSWR from 'swr';
import { api } from '@/lib/api/client';
import { Camera, PaginatedResponse, CameraFilterParams } from '@/lib/types';
import { wsClient } from '@/lib/ws/client';

export function normalizeCamera(raw: any): Camera {
  if (!raw) {
    return {
      id: 'cam_default',
      name: 'Default Camera',
      location: 'Main Perimeter',
      rtsp_url: 'rtsp://localhost:8554/live',
      status: 'offline',
      resolution: '1920x1080',
      fps: 30,
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };
  }

  const liveState = raw.live?.state;
  let status: Camera['status'] = 'offline';
  if (raw.status === 'online' || raw.status === 'offline' || raw.status === 'error') {
    status = raw.status;
  } else if (liveState === 'streaming') {
    status = 'online';
  } else if (liveState === 'error') {
    status = 'error';
  } else if (liveState === 'connecting' || liveState === 'reconnecting') {
    status = 'online';
  }

  return {
    id: String(raw.id),
    name: raw.name || `Camera ${raw.id}`,
    location: raw.location || raw.zone || 'Unassigned Zone',
    rtsp_url: raw.rtsp_url || raw.source || '',
    status,
    resolution: raw.resolution || (raw.live?.width ? `${raw.live.width}x${raw.live.height}` : '1920x1080'),
    fps: raw.fps || raw.live?.fps || 30,
    zone_id: raw.zone_id || raw.zone,
    created_at: raw.created_at || new Date().toISOString(),
    updated_at: raw.updated_at || new Date().toISOString(),
  };
}

export function useCameras(params?: CameraFilterParams) {
  const queryKey = ['/cameras', params ? JSON.stringify(params) : ''];

  const { data, error, isLoading, mutate } = useSWR<any>(
    queryKey,
    () => api.get<any>('/cameras', params as Record<string, unknown>),
    {
      revalidateOnFocus: true,
      dedupingInterval: 5000,
    }
  );

  // Real-time camera status update via WebSocket
  useEffect(() => {
    const unsubscribe = wsClient.subscribe<{ camera_id: string; status: 'online' | 'offline' | 'error' }>(
      'camera_status',
      (payload) => {
        if (!payload?.camera_id) return;
        mutate((current: any) => {
          if (!current) return current;
          if (Array.isArray(current)) {
            return current.map((cam) =>
              String(cam.id) === String(payload.camera_id) ? { ...cam, status: payload.status } : cam
            );
          }
          if (Array.isArray(current.data)) {
            const updated = current.data.map((cam: any) =>
              String(cam.id) === String(payload.camera_id) ? { ...cam, status: payload.status } : cam
            );
            return { ...current, data: updated };
          }
          return current;
        }, false);
      }
    );

    return () => {
      unsubscribe();
    };
  }, [mutate]);

  const rawList: any[] = Array.isArray(data) ? data : (data?.data ?? []);
  const cameras: Camera[] = rawList.map(normalizeCamera);

  const createCamera = useCallback(
    async (cameraData: { name: string; source: string; zone?: string; rtsp_url?: string; location?: string }): Promise<Camera> => {
      const payload = {
        name: cameraData.name,
        source: cameraData.source || cameraData.rtsp_url || '',
        zone: cameraData.zone || cameraData.location || 'Unassigned',
      };
      const created = await api.post<any>('/cameras', payload);
      mutate();
      return normalizeCamera(created);
    },
    [mutate]
  );

  const startCamera = useCallback(
    async (id: string): Promise<any> => {
      const res = await api.post(`/cameras/${id}/start`);
      mutate();
      return res;
    },
    [mutate]
  );

  const stopCamera = useCallback(
    async (id: string): Promise<any> => {
      const res = await api.post(`/cameras/${id}/stop`);
      mutate();
      return res;
    },
    [mutate]
  );

  const restartCamera = useCallback(
    async (id: string): Promise<any> => {
      const res = await api.post(`/cameras/${id}/restart`);
      mutate();
      return res;
    },
    [mutate]
  );

  const deleteCamera = useCallback(
    async (id: string): Promise<void> => {
      await api.delete(`/cameras/${id}`);
      mutate();
    },
    [mutate]
  );

  return {
    data,
    cameras,
    total: Array.isArray(data) ? data.length : (data?.total ?? cameras.length),
    totalPages: data?.total_pages ?? 1,
    page: data?.page ?? 1,
    error,
    isLoading,
    mutate,
    createCamera,
    startCamera,
    stopCamera,
    restartCamera,
    deleteCamera,
  };
}

export function useCamera(id?: string) {
  const queryKey = id ? `/cameras/${id}` : null;

  const { data, error, isLoading, mutate } = useSWR<Camera>(
    queryKey,
    () => (id ? api.get<Camera>(`/cameras/${id}`) : Promise.reject('No ID')),
    {
      revalidateOnFocus: true,
    }
  );

  // Listen for WS status updates specifically for this camera
  useEffect(() => {
    if (!id) return;

    const unsubscribe = wsClient.subscribe<{ camera_id: string; status: 'online' | 'offline' | 'error' }>(
      'camera_status',
      (payload) => {
        if (payload?.camera_id === id) {
          mutate((current) => {
            if (!current) return current;
            return { ...current, status: payload.status };
          }, false);
        }
      }
    );

    return () => {
      unsubscribe();
    };
  }, [id, mutate]);

  const updateCamera = useCallback(
    async (cameraData: Partial<Camera>): Promise<Camera> => {
      if (!id) throw new Error('Camera ID is required');
      const updated = await api.put<Camera>(`/cameras/${id}`, cameraData);
      mutate(updated, false);
      return updated;
    },
    [id, mutate]
  );

  const deleteCamera = useCallback(async (): Promise<void> => {
    if (!id) throw new Error('Camera ID is required');
    await api.delete(`/cameras/${id}`);
    mutate(undefined, false);
  }, [id, mutate]);

  return {
    camera: data,
    error,
    isLoading,
    mutate,
    updateCamera,
    deleteCamera,
  };
}
