'use client';

import { useState, useEffect, useCallback } from 'react';
import { api, ApiError } from '@/lib/api/client';
import { User } from '@/lib/types';
import { wsClient } from '@/lib/ws/client';

export function useAuth() {
  const [user, setUser] = useState<User | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);

  // Initialize auth state from localStorage and verify with backend
  useEffect(() => {
    let isMounted = true;

    async function initAuth() {
      if (typeof window === 'undefined') return;

      const token = localStorage.getItem('suraksha_token');
      const cachedUser = localStorage.getItem('suraksha_user');

      if (!token) {
        if (isMounted) {
          setUser(null);
          setIsLoading(false);
        }
        return;
      }

      if (cachedUser) {
        try {
          setUser(JSON.parse(cachedUser));
        } catch {
          // invalid cached json
        }
      }

      try {
        const rawUser = await api.get<any>('/auth/me');
        if (isMounted) {
          const verifiedUser: User = {
            id: String(rawUser.id || 'usr_1'),
            name: rawUser.name || rawUser.username || 'Command Operator',
            email: rawUser.email || (rawUser.username ? `${rawUser.username}@suraksha.internal` : 'operator@suraksha.internal'),
            role: rawUser.role || 'operator',
            avatar: rawUser.avatar,
          };
          setUser(verifiedUser);
          localStorage.setItem('suraksha_user', JSON.stringify(verifiedUser));
        }
      } catch (err) {
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          if (isMounted) {
            localStorage.removeItem('suraksha_token');
            localStorage.removeItem('suraksha_user');
            setUser(null);
          }
        }
      } finally {
        if (isMounted) {
          setIsLoading(false);
        }
      }
    }

    initAuth();

    return () => {
      isMounted = false;
    };
  }, []);

  const login = useCallback(async (identifier: string, password: string): Promise<User> => {
    setIsLoading(true);
    try {
      const response = await api.post<any>('/auth/login', {
        username: identifier,
        email: identifier,
        password,
      });

      const token = response.token || response.access_token || '';
      const rawUser = response.user || { id: 'usr_1', username: identifier, role: 'operator' };
      const loggedInUser: User = {
        id: String(rawUser.id || 'usr_1'),
        name: rawUser.name || rawUser.username || identifier,
        email: rawUser.email || `${identifier}@suraksha.internal`,
        role: rawUser.role || 'operator',
        avatar: rawUser.avatar,
      };

      if (typeof window !== 'undefined') {
        localStorage.setItem('suraksha_token', token);
        localStorage.setItem('suraksha_user', JSON.stringify(loggedInUser));
      }

      setUser(loggedInUser);
      // Reconnect WebSocket with new token
      wsClient.disconnect();
      wsClient.connect();

      return loggedInUser;
    } finally {
      setIsLoading(false);
    }
  }, []);

  const logout = useCallback(() => {
    if (typeof window !== 'undefined') {
      localStorage.removeItem('suraksha_token');
      localStorage.removeItem('suraksha_user');
    }
    setUser(null);
    wsClient.disconnect();
  }, []);

  return {
    user,
    isAuthenticated: !!user,
    isLoading,
    login,
    logout,
  };
}
