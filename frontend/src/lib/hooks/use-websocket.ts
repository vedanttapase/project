'use client';

import React, { createContext, useContext, useEffect, useState, useCallback, useMemo } from 'react';
import { wsClient, ConnectionState, MessageHandler } from '@/lib/ws/client';
import { WsMessage, WsMessageType } from '@/lib/types';

interface WebSocketContextType {
  isConnected: boolean;
  connectionState: ConnectionState;
  lastMessage: WsMessage | null;
  subscribe: <T = unknown>(type: WsMessageType | string, callback: MessageHandler<T>) => () => void;
  send: (data: unknown) => boolean;
}

const WebSocketContext = createContext<WebSocketContextType | null>(null);

export function WebSocketProvider({ children }: { children: React.ReactNode }) {
  const [connectionState, setConnectionState] = useState<ConnectionState>(wsClient.getState());
  const [lastMessage, setLastMessage] = useState<WsMessage | null>(null);

  useEffect(() => {
    // Connect on mount
    wsClient.connect();

    // Listen to connection state updates
    const unsubscribeState = wsClient.onStateChange((state) => {
      setConnectionState(state);
    });

    // Listen to all incoming messages to update lastMessage
    const unsubscribeMessages = wsClient.subscribe('*', (_payload, message) => {
      setLastMessage(message);
    });

    return () => {
      unsubscribeState();
      unsubscribeMessages();
      wsClient.disconnect();
    };
  }, []);

  const subscribe = useCallback(
    <T = unknown>(type: WsMessageType | string, callback: MessageHandler<T>) => {
      return wsClient.subscribe<T>(type, callback);
    },
    []
  );

  const send = useCallback((data: unknown): boolean => {
    return wsClient.send(data);
  }, []);

  const value = useMemo(
    () => ({
      isConnected: connectionState === 'connected',
      connectionState,
      lastMessage,
      subscribe,
      send,
    }),
    [connectionState, lastMessage, subscribe, send]
  );

  return React.createElement(WebSocketContext.Provider, { value }, children);
}

export function useWebSocket(): WebSocketContextType {
  const context = useContext(WebSocketContext);
  if (!context) {
    // If used outside provider, fallback to client instance directly to prevent hard crashes
    return {
      isConnected: wsClient.getState() === 'connected',
      connectionState: wsClient.getState(),
      lastMessage: null,
      subscribe: (type, callback) => wsClient.subscribe(type, callback),
      send: (data) => wsClient.send(data),
    };
  }
  return context;
}
