import { WsMessage, WsMessageType } from '@/lib/types';

export type ConnectionState = 'connecting' | 'connected' | 'disconnected' | 'reconnecting';

export type MessageHandler<T = unknown> = (payload: T, message: WsMessage<T>) => void;
export type StateChangeHandler = (state: ConnectionState) => void;

export class WebSocketClient {
  private static instance: WebSocketClient | null = null;
  private ws: WebSocket | null = null;
  private state: ConnectionState = 'disconnected';
  private reconnectAttempt = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private isExplicitDisconnect = false;

  private messageHandlers: Map<string, Set<MessageHandler<any>>> = new Map();
  private stateHandlers: Set<StateChangeHandler> = new Set();

  private constructor() {
    // Private constructor for singleton
  }

  public static getInstance(): WebSocketClient {
    if (!WebSocketClient.instance) {
      WebSocketClient.instance = new WebSocketClient();
    }
    return WebSocketClient.instance;
  }

  public getState(): ConnectionState {
    return this.state;
  }

  private setState(newState: ConnectionState): void {
    if (this.state !== newState) {
      this.state = newState;
      this.stateHandlers.forEach((handler) => {
        try {
          handler(newState);
        } catch (err) {
          console.error('[WebSocket] Error in state change handler:', err);
        }
      });
    }
  }

  public onStateChange(handler: StateChangeHandler): () => void {
    this.stateHandlers.add(handler);
    handler(this.state);
    return () => {
      this.stateHandlers.delete(handler);
    };
  }

  public connect(): void {
    if (typeof window === 'undefined') return;

    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    this.isExplicitDisconnect = false;
    this.setState(this.reconnectAttempt > 0 ? 'reconnecting' : 'connecting');

    let baseUrl = process.env.NEXT_PUBLIC_WS_URL;
    if (!baseUrl && typeof window !== 'undefined') {
      const isHttps = window.location.protocol === 'https:';
      const wsProtocol = isHttps ? 'wss:' : 'ws:';
      const host = window.location.hostname || 'localhost';
      const port = window.location.port === '3000' ? '8000' : (window.location.port || (isHttps ? '443' : '80'));
      baseUrl = `${wsProtocol}//${host}:${port}/ws`;
    }
    baseUrl = baseUrl || 'ws://localhost:8000/ws';
    const token = localStorage.getItem('suraksha_token');
    const wsUrl = token ? `${baseUrl}?token=${encodeURIComponent(token)}` : baseUrl;

    try {
      this.ws = new WebSocket(wsUrl);

      this.ws.onopen = () => {
        this.reconnectAttempt = 0;
        this.setState('connected');
        
        // Immediate auth handshake for backend /ws requirement
        try {
          const token = localStorage.getItem('suraksha_token') || '';
          this.ws?.send(JSON.stringify({ type: 'auth', token }));
        } catch (e) {
          console.error('[WebSocket] Failed to send auth handshake:', e);
        }

        this.startHeartbeat();
      };

      this.ws.onmessage = (event: MessageEvent) => {
        try {
          const rawData = JSON.parse(event.data);
          // Handle heartbeat pong responses silently
          if (rawData?.type === 'pong') return;

          // Normalize payload vs data
          const payload = rawData.payload !== undefined ? rawData.payload : rawData.data;
          const message: WsMessage = {
            type: rawData.type as WsMessageType,
            payload,
            timestamp: rawData.timestamp || new Date().toISOString(),
          };

          // Dispatch to primary type
          const dispatchToType = (msgType: string) => {
            const handlers = this.messageHandlers.get(msgType);
            if (handlers) {
              handlers.forEach((handler) => {
                try {
                  handler(payload, message);
                } catch (handlerErr) {
                  console.error(`[WebSocket] Handler error for ${msgType}:`, handlerErr);
                }
              });
            }
          };

          dispatchToType(message.type);

          // Support aliases across backend versions:
          // 'detections' <-> 'detection'
          const rawType = message.type as string;
          if (rawType === 'detections') dispatchToType('detection');
          if (rawType === 'detection') dispatchToType('detections');
          // 'incident' <-> 'alert'
          if (rawType === 'incident') dispatchToType('alert');
          if (rawType === 'alert') dispatchToType('incident');
          // 'frame' <-> 'feed_frame'
          if (rawType === 'frame') dispatchToType('feed_frame');
          if (rawType === 'feed_frame') dispatchToType('frame');

          // Also trigger wildcard subscribers
          const wildcardHandlers = this.messageHandlers.get('*');
          if (wildcardHandlers) {
            wildcardHandlers.forEach((handler) => {
              try {
                handler(payload, message);
              } catch (wildcardErr) {
                console.error('[WebSocket] Wildcard handler error:', wildcardErr);
              }
            });
          }
        } catch {
          // Ignore parse errors or non-JSON messages
        }
      };

      this.ws.onclose = () => {
        this.stopHeartbeat();
        this.ws = null;
        if (!this.isExplicitDisconnect) {
          this.setState('disconnected');
          this.scheduleReconnect();
        } else {
          this.setState('disconnected');
        }
      };

      this.ws.onerror = () => {
        // Will trigger onclose subsequently
      };
    } catch {
      this.setState('disconnected');
      this.scheduleReconnect();
    }
  }

  public disconnect(): void {
    this.isExplicitDisconnect = true;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.stopHeartbeat();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.setState('disconnected');
  }

  private scheduleReconnect(): void {
    if (this.isExplicitDisconnect || this.reconnectTimer) return;

    // Exponential backoff: 1s, 2s, 4s, 8s, 16s, up to max 30s
    const delay = Math.min(1000 * Math.pow(2, this.reconnectAttempt), 30000);
    this.reconnectAttempt++;
    this.setState('reconnecting');

    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delay);
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatTimer = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        try {
          this.ws.send(JSON.stringify({ type: 'ping', timestamp: new Date().toISOString() }));
        } catch {
          // Socket send failed
        }
      }
    }, 30000);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  public send(data: unknown): boolean {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        const payload = typeof data === 'string' ? data : JSON.stringify(data);
        this.ws.send(payload);
        return true;
      } catch (err) {
        console.error('[WebSocket] Failed to send message:', err);
        return false;
      }
    }
    return false;
  }

  public subscribe<T = unknown>(
    type: WsMessageType | string,
    handler: MessageHandler<T>
  ): () => void {
    if (!this.messageHandlers.has(type)) {
      this.messageHandlers.set(type, new Set());
    }
    this.messageHandlers.get(type)!.add(handler as MessageHandler<any>);

    return () => {
      this.unsubscribe(type, handler);
    };
  }

  public unsubscribe<T = unknown>(
    type: WsMessageType | string,
    handler: MessageHandler<T>
  ): void {
    const handlers = this.messageHandlers.get(type);
    if (handlers) {
      handlers.delete(handler as MessageHandler<any>);
      if (handlers.size === 0) {
        this.messageHandlers.delete(type);
      }
    }
  }
}

export const wsClient = WebSocketClient.getInstance();
