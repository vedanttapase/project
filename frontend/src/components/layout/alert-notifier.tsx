'use client';

import * as React from 'react';
import Link from 'next/link';
import { ShieldAlert, X, Volume2, VolumeX, ChevronRight, Clock, Radio, AlertTriangle } from 'lucide-react';
import { Alert } from '@/lib/types';
import { wsClient } from '@/lib/ws/client';
import { normalizeAlert } from '@/lib/hooks/use-alerts';
import { Button } from '@/components/ui/button';
import { formatDate, formatRelativeTime } from '@/lib/utils';
import { parseISO, isValid } from 'date-fns';

// Strict Freshness: Alerts older than 60 seconds must NEVER trigger the siren or emergency modal
export const FRESHNESS_THRESHOLD_MS = 60 * 1000; // 60 seconds

export function isAlertFresh(timestamp?: string, maxAgeMs = FRESHNESS_THRESHOLD_MS): boolean {
  if (!timestamp) return false;
  try {
    const parsed = typeof timestamp === 'string' ? parseISO(timestamp) : new Date(timestamp);
    if (!isValid(parsed)) return false;
    const diff = Date.now() - parsed.getTime();
    // Allow up to 30s clock skew into future, and up to maxAgeMs in past
    return diff >= -30000 && diff <= maxAgeMs;
  } catch {
    return false;
  }
}

export function AlertNotifier() {
  const [activeAlert, setActiveAlert] = React.useState<Alert | null>(null);
  const [soundEnabled, setSoundEnabled] = React.useState(true);
  const audioContextRef = React.useRef<AudioContext | null>(null);
  const autoDismissTimerRef = React.useRef<NodeJS.Timeout | null>(null);

  const playAlertSiren = React.useCallback(() => {
    if (!soundEnabled || typeof window === 'undefined') return;

    try {
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      if (!AudioCtx) return;

      const ctx = audioContextRef.current || new AudioCtx();
      audioContextRef.current = ctx;

      if (ctx.state === 'suspended') {
        ctx.resume();
      }

      // Play alert chime
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      osc.type = 'sawtooth';
      // Pitch drop alert tone
      const now = ctx.currentTime;
      osc.frequency.setValueAtTime(880, now);
      osc.frequency.exponentialRampToValueAtTime(440, now + 0.35);

      gain.gain.setValueAtTime(0.25, now);
      gain.gain.exponentialRampToValueAtTime(0.01, now + 0.35);

      osc.connect(gain);
      gain.connect(ctx.destination);

      osc.start(now);
      osc.stop(now + 0.35);
    } catch {
      // Audio autoplay policy might prevent playback before user interaction
    }
  }, [soundEnabled]);

  React.useEffect(() => {
    const unsub = wsClient.subscribe<any>('alert', (payload) => {
      if (!payload) return;
      const alert = normalizeAlert(payload);

      // ALERT AGE CHECK: Stale or historical alerts from earlier sessions or initial DB sync
      // must NOT trigger the siren sound or emergency pop-up modal.
      const isFresh = isAlertFresh(alert.timestamp);
      const isCriticalOrHigh = alert.severity === 'critical' || alert.severity === 'high';
      const isNew = alert.status === 'new';

      if (isCriticalOrHigh && isFresh && isNew) {
        setActiveAlert(alert);
        playAlertSiren();

        // Auto-dismiss popup after 15 seconds
        if (autoDismissTimerRef.current) {
          clearTimeout(autoDismissTimerRef.current);
        }
        autoDismissTimerRef.current = setTimeout(() => {
          setActiveAlert(null);
        }, 15000);
      } else if (!isFresh) {
        // Historical / stale alert received via WS: Silently logged without siren
        console.debug('[AlertNotifier] Suppressed stale alert notification:', {
          id: alert.id,
          timestamp: alert.timestamp,
          ageSeconds: alert.timestamp ? (Date.now() - new Date(alert.timestamp).getTime()) / 1000 : null,
        });
      }
    });

    return () => {
      unsub();
      if (autoDismissTimerRef.current) {
        clearTimeout(autoDismissTimerRef.current);
      }
    };
  }, [playAlertSiren]);

  if (!activeAlert) return null;

  const isCritical = activeAlert.severity === 'critical';

  return (
    <div className="fixed top-20 right-6 z-50 max-w-md w-full animate-in slide-in-from-top-4 duration-300">
      <div
        className={`relative overflow-hidden rounded-xl border ${
          isCritical
            ? 'border-red-500/70 bg-gray-950 ring-1 ring-red-500/30'
            : 'border-amber-500/70 bg-gray-950 ring-1 ring-amber-500/30'
        } p-4 shadow-2xl backdrop-blur-xl`}
      >
        <div className="flex items-start gap-3.5">
          <div
            className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${
              isCritical ? 'bg-red-600 text-white animate-pulse' : 'bg-amber-600 text-white'
            } shadow-lg`}
          >
            {isCritical ? <ShieldAlert className="h-5 w-5" /> : <AlertTriangle className="h-5 w-5" />}
          </div>

          <div className="flex-1 min-w-0">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <span
                  className={`text-[11px] font-mono font-bold uppercase tracking-wider ${
                    isCritical ? 'text-red-400' : 'text-amber-400'
                  }`}
                >
                  {isCritical ? 'CRITICAL SECURITY ALERT' : 'HIGH PRIORITY ALERT'}
                </span>
                <span className="inline-flex items-center gap-1 rounded bg-red-950/80 px-1.5 py-0.2 text-[9px] font-mono font-bold text-red-300 border border-red-500/30 animate-pulse">
                  <Radio className="h-2.5 w-2.5 text-red-400" /> LIVE
                </span>
              </div>
              <button
                onClick={() => setSoundEnabled(!soundEnabled)}
                className="text-gray-400 hover:text-white transition-colors p-0.5"
                title={soundEnabled ? 'Mute Alert Sound' : 'Enable Alert Sound'}
              >
                {soundEnabled ? <Volume2 className="h-4 w-4" /> : <VolumeX className="h-4 w-4 text-red-400" />}
              </button>
            </div>

            <p className="mt-1.5 text-sm font-semibold text-white leading-snug break-words">
              {activeAlert.message}
            </p>

            <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-gray-400 font-mono">
              <span className="font-semibold text-gray-300">{activeAlert.camera_name}</span>
              <span>•</span>
              <span className="uppercase text-amber-300 font-bold">{activeAlert.type}</span>
              <span>•</span>
              <span className="flex items-center gap-1 text-gray-400">
                <Clock className="h-3 w-3 text-gray-500" />
                {formatDate(activeAlert.timestamp, 'HH:mm:ss')} ({formatRelativeTime(activeAlert.timestamp)})
              </span>
            </div>

            <div className="mt-3 flex items-center gap-2">
              <Link href={`/alerts?id=${activeAlert.id}`} onClick={() => setActiveAlert(null)}>
                <Button size="sm" variant={isCritical ? 'danger' : 'primary'} className="text-xs gap-1.5 h-8">
                  Respond Now <ChevronRight className="h-3.5 w-3.5" />
                </Button>
              </Link>
              <Button
                size="sm"
                variant="secondary"
                className="text-xs h-8"
                onClick={() => setActiveAlert(null)}
              >
                Dismiss
              </Button>
            </div>
          </div>

          <button
            onClick={() => setActiveAlert(null)}
            className="text-gray-500 hover:text-white p-1"
            aria-label="Close notification"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
