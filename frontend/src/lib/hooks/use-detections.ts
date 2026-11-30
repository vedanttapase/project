'use client';

import { useEffect } from 'react';
import useSWR from 'swr';
import { api } from '@/lib/api/client';
import { Detection, DetectionFilterParams, PaginatedResponse } from '@/lib/types';
import { wsClient } from '@/lib/ws/client';

export function useDetections(params?: DetectionFilterParams) {
  const queryKey = ['/detections', params ? JSON.stringify(params) : ''];

  const { data, error, isLoading, mutate } = useSWR<PaginatedResponse<Detection>>(
    queryKey,
    () => api.get<PaginatedResponse<Detection>>('/detections', params as Record<string, unknown>),
    {
      revalidateOnFocus: true,
      dedupingInterval: 3000,
    }
  );

  // Prepend real-time detections coming over WebSocket
  useEffect(() => {
    const unsubscribe = wsClient.subscribe<Detection>('detection', (newDetection) => {
      if (!newDetection?.id) return;

      // Filter check if camera_id or type filter is active
      if (params?.camera_id && newDetection.camera_id !== params.camera_id) return;
      if (params?.type && newDetection.type !== params.type) return;

      mutate((current) => {
        if (!current || !Array.isArray(current.data)) return current;

        const exists = current.data.some((d) => d.id === newDetection.id);
        if (exists) {
          const updated = current.data.map((d) => (d.id === newDetection.id ? newDetection : d));
          return { ...current, data: updated };
        }

        return {
          ...current,
          total: current.total + 1,
          data: [newDetection, ...current.data],
        };
      }, false);
    });

    return () => {
      unsubscribe();
    };
  }, [params?.camera_id, params?.type, mutate]);

  return {
    data,
    detections: data?.data ?? [],
    total: data?.total ?? 0,
    totalPages: data?.total_pages ?? 1,
    page: data?.page ?? 1,
    error,
    isLoading,
    mutate,
  };
}
