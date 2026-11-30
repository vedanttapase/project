export class ApiError extends Error {
  status: number;
  data?: unknown;

  constructor(status: number, message: string, data?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

const getBaseUrl = (): string => {
  return process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api';
};

const getAuthToken = (): string | null => {
  if (typeof window !== 'undefined') {
    return localStorage.getItem('suraksha_token');
  }
  return null;
};

function buildUrl(path: string, params?: Record<string, unknown>, overrideBase?: string): string {
  const base = (overrideBase || getBaseUrl()).replace(/\/$/, '');
  let cleanPath = path.startsWith('/') ? path : `/${path}`;
  if (base.endsWith('/api') && cleanPath.startsWith('/api/')) {
    cleanPath = cleanPath.slice(4);
  }
  const url = new URL(`${base}${cleanPath}`);

  if (params) {
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== '') {
        if (Array.isArray(value)) {
          value.forEach((v) => url.searchParams.append(key, String(v)));
        } else {
          url.searchParams.append(key, String(value));
        }
      }
    });
  }

  return url.toString();
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  params?: Record<string, unknown>
): Promise<T> {
  const token = getAuthToken();

  const headers: Record<string, string> = {
    'Accept': 'application/json',
    ...(options.headers as Record<string, string>),
  };

  if (options.body && typeof options.body === 'string') {
    headers['Content-Type'] = 'application/json';
  }

  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  const primaryUrl = buildUrl(path, params);
  let response = await fetch(primaryUrl, {
    ...options,
    headers,
  });

  // If 404, fallback between /api/v1 and /api automatically
  if (response.status === 404) {
    let fallbackUrl: string | null = null;
    if (primaryUrl.includes('/api/v1/')) {
      fallbackUrl = primaryUrl.replace('/api/v1/', '/api/');
    } else if (primaryUrl.includes('/api/')) {
      fallbackUrl = primaryUrl.replace('/api/', '/api/v1/');
    }

    if (fallbackUrl) {
      const fallbackResponse = await fetch(fallbackUrl, {
        ...options,
        headers,
      });
      if (fallbackResponse.ok || fallbackResponse.status !== 404) {
        response = fallbackResponse;
      }
    }
  }

  let responseData: any;
  const contentType = response.headers.get('content-type');
  if (contentType && contentType.includes('application/json')) {
    try {
      responseData = await response.json();
    } catch {
      responseData = null;
    }
  } else {
    responseData = await response.text();
  }

  if (!response.ok) {
    if (response.status === 401 && typeof window !== 'undefined' && !window.location.pathname.includes('/login')) {
      localStorage.removeItem('suraksha_token');
      window.location.href = '/login';
    }

    let errorMessage =
      (responseData && typeof responseData === 'object' && (responseData.detail || responseData.message)) ||
      `HTTP Error ${response.status}: ${response.statusText}`;

    if (response.status === 413) {
      errorMessage = 'File exceeds maximum upload size';
    } else if (response.status === 415) {
      errorMessage = 'Unsupported file format';
    }

    throw new ApiError(response.status, errorMessage, responseData);
  }

  return responseData as T;
}

export const api = {
  get<T>(path: string, params?: Record<string, unknown>): Promise<T> {
    return request<T>(path, { method: 'GET' }, params);
  },

  post<T>(path: string, body?: unknown, params?: Record<string, unknown>): Promise<T> {
    return request<T>(
      path,
      {
        method: 'POST',
        body: body !== undefined ? (body instanceof FormData ? body : JSON.stringify(body)) : undefined,
      },
      params
    );
  },

  put<T>(path: string, body?: unknown, params?: Record<string, unknown>): Promise<T> {
    return request<T>(
      path,
      {
        method: 'PUT',
        body: body !== undefined ? (body instanceof FormData ? body : JSON.stringify(body)) : undefined,
      },
      params
    );
  },

  patch<T>(path: string, body?: unknown, params?: Record<string, unknown>): Promise<T> {
    return request<T>(
      path,
      {
        method: 'PATCH',
        body: body !== undefined ? (body instanceof FormData ? body : JSON.stringify(body)) : undefined,
      },
      params
    );
  },

  del<T>(path: string, params?: Record<string, unknown>): Promise<T> {
    return request<T>(path, { method: 'DELETE' }, params);
  },

  delete<T>(path: string, params?: Record<string, unknown>): Promise<T> {
    return request<T>(path, { method: 'DELETE' }, params);
  },

  detectImage(file: File | FormData, cameraId = 'upload'): Promise<any> {
    const formData = file instanceof FormData ? file : new FormData();
    if (file instanceof File) {
      formData.append('file', file);
      formData.append('camera_id', cameraId);
    }
    return request<any>('/detect/image', {
      method: 'POST',
      body: formData,
    });
  },

  detectVideo(file: File | FormData, cameraId = 'video-upload'): Promise<any> {
    const formData = file instanceof FormData ? file : new FormData();
    if (file instanceof File) {
      formData.append('file', file);
      formData.append('camera_id', cameraId);
    }
    return request<any>('/detect/video', {
      method: 'POST',
      body: formData,
    });
  },
};

/**
 * Default SWR-compatible fetcher function
 */
export const fetcher = async <T = unknown>(url: string): Promise<T> => {
  return api.get<T>(url);
};
