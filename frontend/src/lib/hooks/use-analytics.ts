'use client';

import useSWR from 'swr';
import { api } from '@/lib/api/client';
import { AnalyticsSummary } from '@/lib/types';

export function useAnalytics(params?: Record<string, unknown>) {
  const queryKey = ['/analytics/summary', params ? JSON.stringify(params) : ''];

  const { data, error, isLoading, mutate } = useSWR<AnalyticsSummary>(
    queryKey,
    () => api.get<AnalyticsSummary>('/analytics/summary', params),
    {
      refreshInterval: 60000, // 60 seconds auto refresh
      revalidateOnFocus: true,
      dedupingInterval: 10000,
    }
  );

  return {
    summary: data,
    data,
    error,
    isLoading,
    mutate,
  };
}

export function useAnalyticsTrends(params?: Record<string, unknown>) {
  const queryKey = ['/analytics/trends', params ? JSON.stringify(params) : ''];

  const { data, error, isLoading, mutate } = useSWR<any>(
    queryKey,
    () => api.get<any>('/analytics/trends', params),
    {
      refreshInterval: 60000,
      revalidateOnFocus: true,
    }
  );

  return {
    trends: data,
    error,
    isLoading,
    mutate,
  };
}
