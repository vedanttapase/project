'use client';

import * as React from 'react';
import {
  FileText,
  Search,
  Filter,
  Download,
  RefreshCw,
  Terminal,
  Shield,
  Activity,
  AlertTriangle,
  Info,
  CheckCircle,
  XCircle,
} from 'lucide-react';
import { PageContainer } from '@/components/layout/page-container';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { useWebSocket } from '@/lib/hooks/use-websocket';
import { api } from '@/lib/api/client';
import { cn, formatDate } from '@/lib/utils';

export interface AuditLogEntry {
  id: string;
  timestamp: string;
  level: 'INFO' | 'WARN' | 'ERROR' | 'AUDIT';
  component: 'DETECTOR' | 'RISK_ENGINE' | 'WEBSOCKET' | 'AUTH' | 'CAMERA' | 'RULE';
  message: string;
  details?: Record<string, any>;
}

const INITIAL_LOGS: AuditLogEntry[] = [];

export default function LogsPage() {
  const [logs, setLogs] = React.useState<AuditLogEntry[]>(INITIAL_LOGS);
  const [levelFilter, setLevelFilter] = React.useState<string>('all');
  const [componentFilter, setComponentFilter] = React.useState<string>('all');
  const [searchQuery, setSearchQuery] = React.useState('');
  const [isLiveStream, setIsLiveStream] = React.useState(true);
  const { lastMessage } = useWebSocket();

  // Listen to incoming WebSocket messages and append audit events
  React.useEffect(() => {
    if (!lastMessage || !isLiveStream) return;

    const newEntry: AuditLogEntry = {
      id: `log_${Date.now()}`,
      timestamp: lastMessage.timestamp || new Date().toISOString(),
      level: lastMessage.type === 'alert' ? 'WARN' : 'INFO',
      component: lastMessage.type === 'detection' ? 'DETECTOR' : 'WEBSOCKET',
      message: `WebSocket event [${lastMessage.type.toUpperCase()}]: ${JSON.stringify(lastMessage.payload).slice(0, 100)}`,
      details: typeof lastMessage.payload === 'object' ? (lastMessage.payload as any) : undefined,
    };

    setLogs((prev) => [newEntry, ...prev.slice(0, 199)]);
  }, [lastMessage, isLiveStream]);

  // Fetch real detections / incidents history to populate logs
  React.useEffect(() => {
    async function loadRecentHistory() {
      try {
        const [detectionsRes, incidentsRes] = await Promise.allSettled([
          api.get<any[]>('/detections', { limit: 50 }),
          api.get<any>('/incidents', { limit: 50 }),
        ]);

        const realLogs: AuditLogEntry[] = [];

        if (detectionsRes.status === 'fulfilled' && Array.isArray(detectionsRes.value)) {
          detectionsRes.value.forEach((d: any, idx: number) => {
            realLogs.push({
              id: `det_log_${d.id || idx}`,
              timestamp: d.observed_at || new Date().toISOString(),
              level: 'INFO',
              component: 'DETECTOR',
              message: `Tracked ${d.class_name || 'person'} on camera ${d.camera_id || 'cam_1'} (confidence: ${(Number(d.confidence || 0.9) * 100).toFixed(0)}%)`,
              details: d,
            });
          });
        }

        if (incidentsRes.status === 'fulfilled') {
          const incData = Array.isArray(incidentsRes.value)
            ? incidentsRes.value
            : (incidentsRes.value as any)?.data || [];
          if (Array.isArray(incData)) {
            incData.forEach((inc: any) => {
              realLogs.push({
                id: `inc_log_${inc.id}`,
                timestamp: inc.created_at || new Date().toISOString(),
                level: inc.severity?.toLowerCase() === 'critical' ? 'ERROR' : 'WARN',
                component: 'RISK_ENGINE',
                message: `Incident #${inc.id} [${inc.type}]: ${inc.description || inc.title || inc.note || 'Incident logged'} on camera ${inc.camera_name || inc.camera || inc.camera_id || 'unknown'}`,
                details: inc,
              });

              if (Array.isArray(inc.timeline)) {
                inc.timeline.forEach((t: any) => {
                  realLogs.push({
                    id: `tl_log_${t.id || Math.random().toString(36).substring(7)}`,
                    timestamp: t.timestamp || inc.created_at,
                    level: 'AUDIT',
                    component: 'AUTH',
                    message: `Incident #${inc.id} Operator Action: ${t.description || t.type} by ${t.user || 'officer'}`,
                    details: t,
                  });
                });
              }
            });
          }
        }

        realLogs.sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime());

        if (realLogs.length > 0) {
          setLogs((prev) => {
            const seen = new Set<string>();
            const combined: AuditLogEntry[] = [];
            for (const item of [...prev, ...realLogs]) {
              if (!seen.has(item.id)) {
                seen.add(item.id);
                combined.push(item);
              }
            }
            return combined;
          });
        }
      } catch {
        // Safe fallback
      }
    }
    loadRecentHistory();
  }, []);

  const filteredLogs = React.useMemo(() => {
    return logs.filter((log) => {
      if (levelFilter !== 'all' && log.level !== levelFilter) return false;
      if (componentFilter !== 'all' && log.component !== componentFilter) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        return (
          log.message.toLowerCase().includes(q) ||
          log.component.toLowerCase().includes(q) ||
          log.level.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [logs, levelFilter, componentFilter, searchQuery]);

  const handleExport = () => {
    const jsonString = `data:text/json;charset=utf-8,${encodeURIComponent(
      JSON.stringify(filteredLogs, null, 2)
    )}`;
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute('href', jsonString);
    downloadAnchor.setAttribute('download', `suraksha_audit_logs_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  return (
    <PageContainer
      title="System Telemetry & Audit Logs"
      description="Immutable security event records, operator decisions, and computer vision runtime diagnostics"
    >
      {/* Control & Filter Toolbar */}
      <div className="flex flex-col md:flex-row items-stretch md:items-center justify-between gap-4 py-2 border-b border-gray-800">
        <div className="flex items-center gap-2 overflow-x-auto">
          {['all', 'INFO', 'WARN', 'AUDIT', 'ERROR'].map((lvl) => (
            <button
              key={lvl}
              onClick={() => setLevelFilter(lvl)}
              className={cn(
                'px-3 py-1.5 rounded-lg text-xs font-mono uppercase tracking-wider transition-colors',
                levelFilter === lvl
                  ? lvl === 'ERROR'
                    ? 'bg-red-600 text-white font-bold'
                    : lvl === 'WARN'
                    ? 'bg-amber-600 text-white font-bold'
                    : lvl === 'AUDIT'
                    ? 'bg-purple-600 text-white font-bold'
                    : 'bg-blue-600 text-white font-bold'
                  : 'bg-gray-900 border border-gray-800 text-gray-400 hover:text-white'
              )}
            >
              {lvl}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <select
            value={componentFilter}
            onChange={(e) => setComponentFilter(e.target.value)}
            className="h-9 rounded-lg border border-gray-800 bg-gray-900 px-3 text-xs font-mono text-white focus:border-blue-500 focus:outline-none"
          >
            <option value="all">ALL SUBSYSTEMS</option>
            <option value="DETECTOR">DETECTOR (YOLO/CV)</option>
            <option value="RISK_ENGINE">RISK ENGINE (XGB/GBM)</option>
            <option value="WEBSOCKET">WEBSOCKET (WS_HUB)</option>
            <option value="AUTH">AUTH & ACCESS</option>
            <option value="CAMERA">CAMERA FEED</option>
          </select>

          <div className="relative w-full sm:w-60">
            <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-gray-500">
              <Search className="h-3.5 w-3.5" />
            </div>
            <Input
              type="text"
              placeholder="Search log messages..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-9 pl-9 text-xs bg-gray-900 border-gray-800 text-white font-mono"
            />
          </div>

          <Button
            variant="outline"
            size="sm"
            onClick={handleExport}
            className="text-xs font-mono gap-1.5 px-3 shrink-0 border-gray-700 text-gray-300 hover:text-white"
          >
            <Download className="h-3.5 w-3.5" />
            Export
          </Button>
        </div>
      </div>

      {/* Terminal View / Log Records */}
      <Card className="border-gray-800 bg-gray-950 shadow-2xl font-mono text-xs overflow-hidden">
        <CardHeader className="py-3 px-5 border-b border-gray-800 bg-gray-900/60 flex flex-row items-center justify-between">
          <div className="flex items-center gap-2 text-gray-300">
            <Terminal className="h-4 w-4 text-emerald-400" />
            <span className="font-bold text-xs uppercase tracking-wider">
              Surveillance Audit Terminal Stream ({filteredLogs.length} Records)
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setIsLiveStream(!isLiveStream)}
              className={cn(
                'flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-semibold border transition-colors',
                isLiveStream
                  ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                  : 'bg-gray-800 text-gray-400 border-gray-700'
              )}
            >
              <span className={cn('h-1.5 w-1.5 rounded-full', isLiveStream ? 'bg-emerald-400 animate-ping' : 'bg-gray-500')} />
              {isLiveStream ? 'LIVE STREAM' : 'STREAM PAUSED'}
            </button>
          </div>
        </CardHeader>
        <CardContent className="p-0">
          <div className="divide-y divide-gray-800/40 max-h-[600px] overflow-y-auto">
            {filteredLogs.length === 0 ? (
              <div className="py-16 text-center text-gray-600 font-mono">
                No telemetry log records match the applied filters.
              </div>
            ) : (
              filteredLogs.map((entry) => {
                const isError = entry.level === 'ERROR';
                const isWarn = entry.level === 'WARN';
                const isAudit = entry.level === 'AUDIT';

                return (
                  <div
                    key={entry.id}
                    className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 p-3 hover:bg-gray-900/40 transition-colors"
                  >
                    <div className="flex items-start sm:items-center gap-3">
                      <span className="text-[11px] text-gray-500 shrink-0 select-none">
                        {formatDate(entry.timestamp, 'yyyy-MM-dd HH:mm:ss')}
                      </span>

                      <span
                        className={cn(
                          'px-1.5 py-0.5 rounded text-[10px] font-bold shrink-0',
                          isError && 'bg-red-500/20 text-red-400 border border-red-500/30',
                          isWarn && 'bg-amber-500/20 text-amber-400 border border-amber-500/30',
                          isAudit && 'bg-purple-500/20 text-purple-300 border border-purple-500/30',
                          !isError && !isWarn && !isAudit && 'bg-blue-500/10 text-blue-400 border border-blue-500/20'
                        )}
                      >
                        {entry.level}
                      </span>

                      <span className="text-[11px] text-gray-400 font-semibold shrink-0">
                        [{entry.component}]
                      </span>

                      <span
                        className={cn(
                          'text-xs',
                          isError && 'text-red-300',
                          isWarn && 'text-amber-200',
                          isAudit && 'text-purple-200 font-medium',
                          !isError && !isWarn && !isAudit && 'text-gray-300'
                        )}
                      >
                        {entry.message}
                      </span>
                    </div>

                    <span className="text-[10px] text-gray-600 shrink-0 font-mono pl-3 sm:pl-0">
                      #{entry.id}
                    </span>
                  </div>
                );
              })
            )}
          </div>
        </CardContent>
      </Card>
    </PageContainer>
  );
}
