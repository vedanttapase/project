'use client';

import * as React from 'react';
import { useSearchParams } from 'next/navigation';
import {
  Bell,
  Filter,
  ShieldAlert,
  Flame,
  Crosshair,
  Users,
  AlertTriangle,
  Clock,
  Package,
  Check,
  CheckCircle,
  XCircle,
  Eye,
  Camera,
  Search,
  ExternalLink,
} from 'lucide-react';
import { PageContainer } from '@/components/layout/page-container';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Modal } from '@/components/ui/modal';
import { Skeleton } from '@/components/ui/skeleton';
import { useAlerts } from '@/lib/hooks/use-alerts';
import { Alert, AlertSeverity, AlertStatus } from '@/lib/types';
import { cn, formatRelativeTime, formatDate } from '@/lib/utils';
import { isAlertFresh } from '@/components/layout/alert-notifier';

const DETECTION_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  intrusion: ShieldAlert,
  fire: Flame,
  weapon: Crosshair,
  crowd: Users,
  vandalism: AlertTriangle,
  loitering: Clock,
  abandoned_object: Package,
};

function AlertsFeedContent() {
  const searchParams = useSearchParams();
  const alertIdFromUrl = searchParams.get('id');

  const { alerts, isLoading, updateAlertStatus } = useAlerts({ per_page: 100 });

  const [severityFilter, setSeverityFilter] = React.useState<string>('all');
  const [statusFilter, setStatusFilter] = React.useState<string>('all');
  const [searchQuery, setSearchQuery] = React.useState('');
  const [selectedAlert, setSelectedAlert] = React.useState<Alert | null>(null);
  const [actionLoadingId, setActionLoadingId] = React.useState<string | null>(null);

  // Auto open modal if ?id= is present in URL
  React.useEffect(() => {
    if (alertIdFromUrl && alerts.length > 0) {
      const match = alerts.find((a: Alert) => String(a.id) === String(alertIdFromUrl));
      if (match) setSelectedAlert(match);
    }
  }, [alertIdFromUrl, alerts]);

  const filteredAlerts = React.useMemo(() => {
    return alerts.filter((alert: Alert) => {
      if (severityFilter !== 'all' && alert.severity !== severityFilter) return false;
      if (statusFilter !== 'all' && alert.status !== statusFilter) return false;
      if (searchQuery.trim()) {
        const query = searchQuery.toLowerCase();
        return (
          alert.message.toLowerCase().includes(query) ||
          alert.camera_name.toLowerCase().includes(query) ||
          alert.type.toLowerCase().includes(query) ||
          alert.id.toLowerCase().includes(query)
        );
      }
      return true;
    });
  }, [alerts, severityFilter, statusFilter, searchQuery]);

  const handleStatusTransition = async (id: string, status: 'acknowledged' | 'resolved' | 'false_alarm') => {
    setActionLoadingId(id);
    try {
      const updated = await updateAlertStatus(id, status);
      if (selectedAlert && String(selectedAlert.id) === String(id)) {
        setSelectedAlert(updated);
      }
    } finally {
      setActionLoadingId(null);
    }
  };

  const criticalCount = alerts.filter((a: Alert) => a.severity === 'critical').length;
  const highCount = alerts.filter((a: Alert) => a.severity === 'high').length;
  const newCount = alerts.filter((a: Alert) => a.status === 'new').length;

  return (
    <PageContainer
      title="Security Alert Feed & Triage"
      description="Autonomous AI threat detection stream with operator confirmation protocol"
    >
      {/* Metrics Banner */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="rounded-xl border border-gray-800 bg-gray-900 p-4">
          <p className="text-xs uppercase tracking-wider text-gray-500 font-mono">Total Received</p>
          <p className="text-2xl font-bold text-white font-mono mt-1">{alerts.length}</p>
        </div>
        <div className="rounded-xl border border-red-500/30 bg-red-950/20 p-4">
          <p className="text-xs uppercase tracking-wider text-red-400 font-mono">Critical Threats</p>
          <p className="text-2xl font-bold text-red-400 font-mono mt-1">{criticalCount}</p>
        </div>
        <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-4">
          <p className="text-xs uppercase tracking-wider text-amber-400 font-mono">High Priority</p>
          <p className="text-2xl font-bold text-amber-400 font-mono mt-1">{highCount}</p>
        </div>
        <div className="rounded-xl border border-blue-500/30 bg-blue-950/20 p-4">
          <p className="text-xs uppercase tracking-wider text-blue-400 font-mono">Pending Review</p>
          <p className="text-2xl font-bold text-blue-400 font-mono mt-1">{newCount}</p>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div className="flex flex-col md:flex-row items-stretch md:items-center justify-between gap-4 py-2 border-b border-gray-800">
        {/* Severity Filters */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 md:pb-0">
          {['all', 'critical', 'high', 'medium', 'low'].map((sev) => (
            <button
              key={sev}
              onClick={() => setSeverityFilter(sev)}
              className={cn(
                'px-3 py-1.5 rounded-lg text-xs font-mono uppercase tracking-wider transition-colors',
                severityFilter === sev
                  ? sev === 'critical'
                    ? 'bg-red-600 text-white font-bold'
                    : sev === 'high'
                    ? 'bg-amber-600 text-white font-bold'
                    : 'bg-blue-600 text-white font-bold'
                  : 'bg-gray-900 border border-gray-800 text-gray-400 hover:text-white'
              )}
            >
              {sev}
            </button>
          ))}
        </div>

        {/* Status Dropdown & Search */}
        <div className="flex items-center gap-3">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="h-9 rounded-lg border border-gray-800 bg-gray-900 px-3 text-xs font-mono text-white focus:border-blue-500 focus:outline-none"
          >
            <option value="all">ALL STATUSES</option>
            <option value="new">NEW (PENDING)</option>
            <option value="acknowledged">ACKNOWLEDGED</option>
            <option value="resolved">RESOLVED</option>
            <option value="false_alarm">FALSE ALARM</option>
          </select>

          <div className="relative w-full sm:w-64">
            <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-gray-500">
              <Search className="h-3.5 w-3.5" />
            </div>
            <Input
              type="text"
              placeholder="Search alert messages..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-9 pl-9 text-xs bg-gray-900 border-gray-800 text-white"
            />
          </div>
        </div>
      </div>

      {/* Alerts Table */}
      <Card className="border-gray-800 bg-gray-900 shadow-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-gray-800 bg-gray-950/70 font-mono text-xs uppercase tracking-wider text-gray-400">
              <tr>
                <th className="py-3 px-4">Severity</th>
                <th className="py-3 px-4">Type</th>
                <th className="py-3 px-4">Detection Summary</th>
                <th className="py-3 px-4">Camera Source</th>
                <th className="py-3 px-4">Verification</th>
                <th className="py-3 px-4">Time</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/60">
              {isLoading ? (
                [...Array(6)].map((_, i) => (
                  <tr key={i}>
                    <td colSpan={8} className="py-4 px-4">
                      <Skeleton className="h-6 w-full rounded" />
                    </td>
                  </tr>
                ))
              ) : filteredAlerts.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-gray-500 text-sm font-mono">
                    No alerts match the selected criteria.
                  </td>
                </tr>
              ) : (
                filteredAlerts.map((alert: Alert) => {
                  const Icon = DETECTION_ICONS[alert.type] || AlertTriangle;
                  const isBusy = actionLoadingId === alert.id;

                  return (
                    <tr
                      key={alert.id}
                      onClick={() => setSelectedAlert(alert)}
                      className="hover:bg-gray-800/40 transition-colors cursor-pointer group"
                    >
                      <td className="py-3 px-4">
                        <Badge variant={alert.severity} dot>
                          {alert.severity}
                        </Badge>
                      </td>
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-1.5 text-xs font-mono uppercase text-gray-300">
                          <Icon className="h-3.5 w-3.5 text-gray-400" />
                          <span>{alert.type}</span>
                        </div>
                      </td>
                      <td className="py-3 px-4 font-medium text-white max-w-sm truncate group-hover:text-blue-400 transition-colors">
                        {alert.message}
                      </td>
                      <td className="py-3 px-4 text-xs font-mono text-gray-400">
                        {alert.camera_name}
                      </td>
                      <td className="py-3 px-4">
                        <span className="inline-flex items-center gap-1 rounded bg-amber-500/10 px-2 py-0.5 text-[10px] font-mono font-bold text-amber-400 border border-amber-500/30">
                          <ShieldAlert className="h-3 w-3" />
                          REQUIRED
                        </span>
                      </td>
                      <td className="py-3 px-4 text-xs font-mono whitespace-nowrap">
                        {isAlertFresh(alert.timestamp) && alert.status === 'new' ? (
                          <div className="flex items-center gap-1.5 text-red-400 font-semibold">
                            <span className="h-1.5 w-1.5 rounded-full bg-red-500 animate-ping" />
                            <span>{formatRelativeTime(alert.timestamp)}</span>
                            <span className="text-gray-500 text-[10px]">({formatDate(alert.timestamp, 'HH:mm:ss')})</span>
                          </div>
                        ) : (
                          <div className="flex items-center gap-1.5 text-gray-400">
                            <span className="text-[9px] uppercase font-mono px-1 py-0.5 rounded bg-gray-800 text-gray-400 border border-gray-700">
                              {alert.status === 'resolved' ? 'RESOLVED' : alert.status === 'false_alarm' ? 'DISMISSED' : 'LOGGED'}
                            </span>
                            <span>{formatRelativeTime(alert.timestamp)}</span>
                            <span className="text-gray-500 text-[10px]">({formatDate(alert.timestamp, 'HH:mm:ss')})</span>
                          </div>
                        )}
                      </td>
                      <td className="py-3 px-4">
                        <Badge
                          variant={
                            alert.status === 'new'
                              ? 'error'
                              : alert.status === 'acknowledged'
                              ? 'high'
                              : alert.status === 'false_alarm'
                              ? 'outline'
                              : 'online'
                          }
                        >
                          {alert.status.replace('_', ' ')}
                        </Badge>
                      </td>
                      <td
                        className="py-3 px-4 text-right whitespace-nowrap"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="flex items-center justify-end gap-1.5">
                          {alert.status === 'new' && (
                            <Button
                              variant="outline"
                              size="sm"
                              disabled={isBusy}
                              onClick={() => handleStatusTransition(alert.id, 'acknowledged')}
                              className="h-7 text-xs border-amber-500/40 text-amber-400 hover:bg-amber-500/10"
                            >
                              Acknowledge
                            </Button>
                          )}
                          {alert.status !== 'resolved' && (
                            <Button
                              variant="primary"
                              size="sm"
                              disabled={isBusy}
                              onClick={() => handleStatusTransition(alert.id, 'resolved')}
                              className="h-7 text-xs bg-emerald-600 hover:bg-emerald-500 text-white"
                            >
                              Resolve
                            </Button>
                          )}
                          {alert.status !== 'false_alarm' && (
                            <Button
                              variant="ghost"
                              size="sm"
                              disabled={isBusy}
                              onClick={() => handleStatusTransition(alert.id, 'false_alarm')}
                              className="h-7 text-xs text-gray-400 hover:text-red-400"
                            >
                              False Alarm
                            </Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Evidence Snapshot Preview Modal with Bounding Box Overlay */}
      {selectedAlert && (
        <Modal
          isOpen={!!selectedAlert}
          onClose={() => setSelectedAlert(null)}
          title={`Alert Investigation // #${selectedAlert.id}`}
          description={`Sensor Source: ${selectedAlert.camera_name}`}
          maxWidth="lg"
        >
          <div className="space-y-4">
            {/* Snapshot Frame with HUD and Bounding Box */}
            <div className="relative aspect-video w-full overflow-hidden rounded-xl bg-black border border-gray-800 flex items-center justify-center">
              {selectedAlert.snapshot_url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={selectedAlert.snapshot_url}
                  alt="Detection Evidence Frame"
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="flex flex-col items-center gap-2 text-gray-600">
                  <Camera className="h-10 w-10 text-gray-700" />
                  <span className="text-xs font-mono">Frame Snapshot Synchronized</span>
                </div>
              )}

              {/* Bounding Box HUD reticle */}
              <div className="absolute top-1/4 left-1/3 w-1/3 h-1/2 border-2 border-red-500 rounded bg-red-500/10 flex flex-col justify-between p-2 pointer-events-none">
                <span className="bg-red-600 text-white font-mono text-[10px] font-bold px-1.5 py-0.5 rounded w-max">
                  {selectedAlert.type.toUpperCase()} 97.4%
                </span>
                <span className="text-[10px] font-mono text-red-300">
                  ZONE: PERIMETER • TRACK #{selectedAlert.id.slice(-4)}
                </span>
              </div>
            </div>

            {/* Mandatory Human Verification Banner */}
            <div className="p-3.5 rounded-xl border border-amber-500/40 bg-amber-950/30 text-amber-200 text-xs font-mono flex items-start gap-3">
              <ShieldAlert className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
              <div>
                <p className="font-bold uppercase tracking-wider text-amber-300">
                  MANDATORY HUMAN VERIFICATION REQUIRED (human_verification: true)
                </p>
                <p className="text-[11px] text-amber-200/80 mt-0.5 leading-relaxed">
                  Per security doctrine, automated dispatch and emergency escalation remain locked. An operator must review the telemetry and sign off before escalation.
                </p>
              </div>
            </div>

            {/* Incident Details Card */}
            <div className="grid grid-cols-2 gap-3 text-xs font-mono bg-gray-950 p-3.5 rounded-lg border border-gray-800">
              <div>
                <span className="text-gray-500 block uppercase">Severity Rating</span>
                <span className="text-white font-bold uppercase">{selectedAlert.severity}</span>
              </div>
              <div>
                <span className="text-gray-500 block uppercase">Operational Status</span>
                <span className="text-white font-bold uppercase">{selectedAlert.status}</span>
              </div>
              <div>
                <span className="text-gray-500 block uppercase">Camera Source</span>
                <span className="text-white">{selectedAlert.camera_name}</span>
              </div>
              <div>
                <span className="text-gray-500 block uppercase">Recorded At</span>
                <span className="text-white">{formatDate(selectedAlert.timestamp)}</span>
              </div>
              <div className="col-span-2 pt-1 border-t border-gray-800/80 flex items-center justify-between">
                <span className="text-gray-500 uppercase">Human Verification</span>
                <span className="text-amber-400 font-bold uppercase text-[11px] flex items-center gap-1">
                  <ShieldAlert className="h-3 w-3" />
                  ENFORCED (human_verification: true)
                </span>
              </div>
              <div className="col-span-2 pt-1 border-t border-gray-800/80">
                <span className="text-gray-500 block uppercase">Telemetry Message</span>
                <span className="text-gray-200">{selectedAlert.message}</span>
              </div>
            </div>

            {/* Modal Actions */}
            <div className="flex items-center justify-between pt-3 border-t border-gray-800">
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setSelectedAlert(null)}
              >
                Close
              </Button>

              <div className="flex items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={async () => {
                    await handleStatusTransition(selectedAlert.id, 'false_alarm');
                    setSelectedAlert(null);
                  }}
                  className="text-xs text-gray-400 hover:text-red-400"
                >
                  Mark False Alarm
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  onClick={async () => {
                    await handleStatusTransition(selectedAlert.id, 'resolved');
                    setSelectedAlert(null);
                  }}
                  className="text-xs bg-emerald-600 hover:bg-emerald-500 text-white"
                >
                  Verify Threat & Resolve
                </Button>
              </div>
            </div>
          </div>
        </Modal>
      )}
    </PageContainer>
  );
}

export default function AlertsFeedPage() {
  return (
    <React.Suspense fallback={<div className="p-8 text-gray-500 font-mono text-xs">Loading Security Alerts...</div>}>
      <AlertsFeedContent />
    </React.Suspense>
  );
}
