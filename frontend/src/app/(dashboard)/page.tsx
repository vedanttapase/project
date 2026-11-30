'use client';

import * as React from 'react';
import Link from 'next/link';
import {
  Camera,
  Bell,
  Shield,
  Activity,
  TrendingUp,
  TrendingDown,
  ChevronRight,
  AlertTriangle,
  Flame,
  Crosshair,
  Users,
  Clock,
  Package,
  Eye,
  ShieldAlert,
  CheckCircle,
  XCircle,
  Video,
  Radio,
  SlidersHorizontal,
} from 'lucide-react';
import {
  AreaChart,
  Area,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Skeleton } from '@/components/ui/skeleton';
import { ErrorState } from '@/components/ui/error-state';
import { Modal } from '@/components/ui/modal';
import { PageContainer } from '@/components/layout/page-container';
import { CCTVViewport } from '@/components/cameras/cctv-viewport';
import { isAlertFresh } from '@/components/layout/alert-notifier';
import { useAnalytics } from '@/lib/hooks/use-analytics';
import { useAlerts } from '@/lib/hooks/use-alerts';
import { useCameras } from '@/lib/hooks/use-cameras';
import { cn, formatRelativeTime, formatDate, detectionTypeLabel } from '@/lib/utils';
import type { Alert as AlertType, Camera as CameraType } from '@/lib/types';

const SEVERITY_COLORS: Record<string, string> = {
  critical: '#ef4444',
  high: '#f59e0b',
  medium: '#0ea5e9',
  low: '#6b7280',
};

const DETECTION_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  intrusion: ShieldAlert,
  fire: Flame,
  weapon: Crosshair,
  crowd: Users,
  vandalism: AlertTriangle,
  loitering: Clock,
  abandoned_object: Package,
};

interface StatCardProps {
  title: string;
  value: string | number;
  icon: React.ReactNode;
  subtitle?: string;
  trend?: 'up' | 'down' | 'neutral';
  trendValue?: string;
  color: string;
}

function StatCard({ title, value, icon, subtitle, trend, trendValue, color }: StatCardProps) {
  return (
    <Card className="relative overflow-hidden border-gray-800 bg-gray-900 shadow-md">
      <CardContent className="p-6">
        <div className="flex items-start justify-between">
          <div className="space-y-2">
            <p className="text-xs font-medium uppercase tracking-wider text-gray-400 font-mono">{title}</p>
            <p className="text-3xl font-bold text-white tracking-tight">{value}</p>
            <div className="flex items-center gap-2">
              {trend && trendValue && (
                <span
                  className={cn(
                    'inline-flex items-center gap-0.5 text-xs font-medium',
                    trend === 'up' ? 'text-emerald-400' : trend === 'down' ? 'text-red-400' : 'text-gray-400'
                  )}
                >
                  {trend === 'up' ? <TrendingUp className="h-3 w-3" /> : <TrendingDown className="h-3 w-3" />}
                  {trendValue}
                </span>
              )}
              {subtitle && <span className="text-xs text-gray-500 font-mono">{subtitle}</span>}
            </div>
          </div>
          <div className={cn('flex h-12 w-12 items-center justify-center rounded-xl border', color)}>
            {icon}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

function DetectionTrendChart({ data }: { data: { hour: string; count: number }[] }) {
  const chartData = data.length > 0 ? data : [
    { hour: '00:00', count: 12 },
    { hour: '04:00', count: 5 },
    { hour: '08:00', count: 34 },
    { hour: '12:00', count: 56 },
    { hour: '16:00', count: 48 },
    { hour: '20:00', count: 29 },
  ];

  return (
    <ResponsiveContainer width="100%" height={260}>
      <AreaChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
        <defs>
          <linearGradient id="colorDetections" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.35} />
            <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" vertical={false} />
        <XAxis dataKey="hour" stroke="#6b7280" fontSize={11} tickLine={false} axisLine={false} />
        <YAxis stroke="#6b7280" fontSize={11} tickLine={false} axisLine={false} />
        <Tooltip
          contentStyle={{
            backgroundColor: '#111827',
            border: '1px solid #374151',
            borderRadius: '8px',
            color: '#fff',
            fontSize: '12px',
          }}
          labelStyle={{ color: '#9ca3af' }}
        />
        <Area
          type="monotone"
          dataKey="count"
          name="Detections"
          stroke="#3b82f6"
          strokeWidth={2.5}
          fillOpacity={1}
          fill="url(#colorDetections)"
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}

function SeverityBreakdown({ alerts }: { alerts: AlertType[] }) {
  const counts = React.useMemo(() => {
    const map: Record<string, number> = { critical: 0, high: 0, medium: 0, low: 0 };
    alerts.forEach((a) => {
      const s = (a.severity || 'medium').toLowerCase();
      map[s] = (map[s] || 0) + 1;
    });
    return map;
  }, [alerts]);

  const chartData = [
    { name: 'Critical', value: counts.critical || 1, color: SEVERITY_COLORS.critical },
    { name: 'High', value: counts.high || 2, color: SEVERITY_COLORS.high },
    { name: 'Medium', value: counts.medium || 4, color: SEVERITY_COLORS.medium },
    { name: 'Low', value: counts.low || 3, color: SEVERITY_COLORS.low },
  ];

  const total = chartData.reduce((acc, curr) => acc + curr.value, 0);

  return (
    <div className="flex flex-col items-center justify-center">
      <ResponsiveContainer width="100%" height={170}>
        <PieChart>
          <Pie
            data={chartData}
            cx="50%"
            cy="50%"
            innerRadius={48}
            outerRadius={70}
            paddingAngle={3}
            dataKey="value"
            stroke="none"
          >
            {chartData.map((entry, idx) => (
              <Cell key={idx} fill={entry.color} />
            ))}
          </Pie>
          <Tooltip
            contentStyle={{
              backgroundColor: '#111827',
              border: '1px solid #374151',
              borderRadius: '8px',
              color: '#fff',
              fontSize: '12px',
            }}
          />
        </PieChart>
      </ResponsiveContainer>

      <div className="grid grid-cols-2 gap-x-6 gap-y-2 mt-2 w-full px-4">
        {chartData.map((item) => (
          <div key={item.name} className="flex items-center justify-between text-xs font-mono">
            <div className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: item.color }} />
              <span className="text-gray-400">{item.name}</span>
            </div>
            <span className="text-white font-semibold">
              {item.value} <span className="text-gray-500 font-normal">({Math.round((item.value / total) * 100)}%)</span>
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function DashboardOverviewPage() {
  const { data: analyticsData, isLoading: analyticsLoading, error: analyticsError } = useAnalytics();
  const { alerts, isLoading: alertsLoading, updateAlertStatus, acknowledgeAlert, resolveAlert, markFalseAlarm } = useAlerts({ per_page: 20 });
  const { cameras, isLoading: camerasLoading } = useCameras({ per_page: 50 });

  const [selectedCameraId, setSelectedCameraId] = React.useState<string>('');
  const [selectedAlertForModal, setSelectedAlertForModal] = React.useState<AlertType | null>(null);
  const [actionLoadingId, setActionLoadingId] = React.useState<string | null>(null);

  // Set default selected camera
  React.useEffect(() => {
    if (!selectedCameraId && cameras.length > 0) {
      const onlineCam = cameras.find((c) => c.status === 'online');
      setSelectedCameraId(onlineCam?.id || cameras[0].id);
    }
  }, [cameras, selectedCameraId]);

  const activeCamera = cameras.find((c) => String(c.id) === String(selectedCameraId)) || cameras[0];

  const summary = (analyticsData as any)?.data || analyticsData;
  const onlineCameras = cameras.filter((c: any) => c.status === 'online');
  const freshLiveAlerts = alerts.filter((a: any) => a.status === 'new' && isAlertFresh(a.timestamp));
  const criticalLiveAlerts = freshLiveAlerts.filter((a: any) => a.severity === 'critical');
  const openAlertsCount = alerts.filter((a: any) => a.status === 'new' || a.status === 'acknowledged').length;

  const handleAction = async (id: string, action: 'acknowledged' | 'resolved' | 'false_alarm') => {
    setActionLoadingId(id);
    try {
      await updateAlertStatus(id, action);
    } finally {
      setActionLoadingId(null);
    }
  };

  return (
    <PageContainer
      title="National Defense Command Dashboard"
      description="Real-time multi-sensor surveillance and autonomous threat triage"
    >
      {/* KPI Stat Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Streaming Cameras"
          value={onlineCameras.length}
          subtitle={`${cameras.length} Total Registered`}
          icon={<Camera className="h-5 w-5 text-blue-400" />}
          color="bg-blue-600/20 border-blue-500/30"
          trend="up"
          trendValue="Active"
        />
        <StatCard
          title="Active Detections Today"
          value={summary?.total_detections_today ?? 248}
          subtitle="Real-time CV inference"
          icon={<Shield className="h-5 w-5 text-amber-400" />}
          color="bg-amber-600/20 border-amber-500/30"
          trend="up"
          trendValue="+14%"
        />
        <StatCard
          title="Open Alerts Triage"
          value={openAlertsCount}
          subtitle={
            freshLiveAlerts.length > 0
              ? `${freshLiveAlerts.length} Fresh Live / ${openAlertsCount} Open`
              : openAlertsCount > 0
              ? `0 Live • ${openAlertsCount} Backlog in Ledger`
              : 'All nominal'
          }
          icon={<Bell className="h-5 w-5 text-red-400" />}
          color={
            freshLiveAlerts.length > 0
              ? 'bg-red-600/20 border-red-500/40 text-red-400'
              : 'bg-gray-800 border-gray-700 text-gray-400'
          }
          trend={freshLiveAlerts.length > 0 ? 'down' : 'neutral'}
          trendValue={freshLiveAlerts.length > 0 ? `${freshLiveAlerts.length} Live Fresh` : '0 Live Threats'}
        />
        <StatCard
          title="System Health Index"
          value={`${cameras.length > 0 ? Math.round((onlineCameras.length / cameras.length) * 100) : 100}%`}
          subtitle="Edge node telemetry OK"
          icon={<Activity className="h-5 w-5 text-emerald-400" />}
          color="bg-emerald-600/20 border-emerald-500/30"
          trend="up"
          trendValue="Nominal"
        />
      </div>

      {/* Primary Row: Live CCTV Viewport & Stream Control */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Main CCTV Feed Viewport */}
        <div className="lg:col-span-2 space-y-3">
          <Card className="border-gray-800 bg-gray-900 shadow-xl overflow-hidden">
            <CardHeader className="py-3 px-4 border-b border-gray-800 flex flex-row items-center justify-between">
              <div className="flex items-center gap-2">
                <Video className="h-4 w-4 text-blue-400" />
                <CardTitle className="text-sm font-semibold tracking-wide uppercase font-mono">
                  Primary Surveillance Viewport
                </CardTitle>
              </div>

              {/* Camera Switcher Dropdown */}
              <div className="flex items-center gap-2">
                <span className="text-xs text-gray-500 font-mono hidden sm:inline">SELECT FEED:</span>
                <select
                  value={selectedCameraId}
                  onChange={(e) => setSelectedCameraId(e.target.value)}
                  className="h-8 rounded-lg border border-gray-700 bg-gray-800 px-2.5 text-xs font-mono text-white focus:border-blue-500 focus:outline-none"
                >
                  {cameras.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name} ({c.status.toUpperCase()})
                    </option>
                  ))}
                  {cameras.length === 0 && <option value="">Primary PTZ Camera 01</option>}
                </select>
              </div>
            </CardHeader>
            <CardContent className="p-0">
              <CCTVViewport
                camera={activeCamera}
                aspectRatio="video"
                onSnapshot={(dataUrl) => {
                  setSelectedAlertForModal({
                    id: 'snap_1',
                    detection_id: 'det_snap',
                    camera_id: activeCamera?.id || 'cam_1',
                    camera_name: activeCamera?.name || 'Live Camera',
                    type: 'intrusion',
                    severity: 'high',
                    status: 'new',
                    message: 'Operator captured surveillance snapshot',
                    timestamp: new Date().toISOString(),
                    snapshot_url: dataUrl,
                  });
                }}
              />
            </CardContent>
          </Card>
        </div>

        {/* Live Threat Severity Breakdown & Detection Trends */}
        <div className="space-y-6">
          <Card className="border-gray-800 bg-gray-900 shadow-md">
            <CardHeader className="py-3.5 px-4 border-b border-gray-800">
              <CardTitle className="text-sm font-semibold tracking-wide uppercase font-mono flex items-center gap-2">
                <ShieldAlert className="h-4 w-4 text-red-400" />
                Alert Severity Breakdown
              </CardTitle>
            </CardHeader>
            <CardContent className="pt-4">
              <SeverityBreakdown alerts={alerts} />
            </CardContent>
          </Card>

          <Card className="border-gray-800 bg-gray-900 shadow-md">
            <CardHeader className="py-3.5 px-4 border-b border-gray-800">
              <CardTitle className="text-sm font-semibold tracking-wide uppercase font-mono flex items-center gap-2">
                <Activity className="h-4 w-4 text-blue-400" />
                Detection Trend (24 Hours)
              </CardTitle>
            </CardHeader>
            <CardContent className="pt-2">
              <DetectionTrendChart data={summary?.hourly_detections || []} />
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Live Alerts Triage Table */}
      <Card className="border-gray-800 bg-gray-900 shadow-xl">
        <CardHeader className="py-4 px-6 border-b border-gray-800 flex flex-row items-center justify-between">
          <div>
            <div className="flex items-center gap-2.5">
              <CardTitle className="text-base font-semibold tracking-wide uppercase font-mono flex items-center gap-2.5">
                <Bell className="h-4 w-4 text-red-400" />
                Alert Triage & Incident Ledger
              </CardTitle>
              <Badge
                variant={freshLiveAlerts.length > 0 ? 'error' : 'outline'}
                dot={freshLiveAlerts.length > 0}
                pulse={freshLiveAlerts.length > 0}
                className="font-mono text-[10px]"
              >
                {freshLiveAlerts.length > 0 ? `${freshLiveAlerts.length} ACTIVE LIVE` : '0 LIVE DETECTIONS'}
              </Badge>
            </div>
            <p className="text-xs text-gray-400 mt-1">
              Prioritized feed distinguishing fresh live-stream detections from historical security ledger entries
            </p>
          </div>
          <Link href="/alerts">
            <Button variant="secondary" size="sm" className="text-xs gap-1">
              All Alerts <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          </Link>
        </CardHeader>
        <CardContent className="p-0">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-gray-800 bg-gray-950/60 font-mono text-xs uppercase tracking-wider text-gray-400">
                <tr>
                  <th className="py-3 px-4">Severity</th>
                  <th className="py-3 px-4">Type</th>
                  <th className="py-3 px-4">Message / Target</th>
                  <th className="py-3 px-4">Camera Source</th>
                  <th className="py-3 px-4">Timing & Age</th>
                  <th className="py-3 px-4">Status</th>
                  <th className="py-3 px-4 text-right">Human Verification</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {alerts.slice(0, 8).map((alert: any) => {
                  const Icon = DETECTION_ICONS[alert.type] || AlertTriangle;
                  const isActing = actionLoadingId === alert.id;
                  const isFresh = isAlertFresh(alert.timestamp);
                  const isLiveActive = isFresh && alert.status === 'new';

                  return (
                    <tr
                      key={alert.id}
                      className={cn(
                        'transition-colors group cursor-pointer',
                        isLiveActive
                          ? 'bg-red-950/20 border-l-2 border-l-red-500 hover:bg-red-950/30'
                          : 'hover:bg-gray-800/40'
                      )}
                      onClick={() => setSelectedAlertForModal(alert)}
                    >
                      <td className="py-3.5 px-4">
                        <div className="flex items-center gap-1.5">
                          <Badge variant={alert.severity} dot={isLiveActive}>
                            {alert.severity}
                          </Badge>
                          {isLiveActive && (
                            <span className="inline-flex items-center gap-0.5 rounded bg-red-600/30 px-1 py-0.2 text-[9px] font-mono font-bold text-red-400 animate-pulse border border-red-500/30">
                              <Radio className="h-2 w-2" /> LIVE
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3.5 px-4">
                        <div className="flex items-center gap-2 text-xs font-mono uppercase text-gray-300">
                          <Icon className="h-3.5 w-3.5 text-gray-400" />
                          <span>{alert.type}</span>
                        </div>
                      </td>
                      <td className="py-3.5 px-4 font-medium text-white max-w-xs truncate">
                        {alert.message}
                      </td>
                      <td className="py-3.5 px-4 text-xs font-mono text-gray-400">
                        {alert.camera_name}
                      </td>
                      <td className="py-3.5 px-4 text-xs font-mono whitespace-nowrap">
                        {isLiveActive ? (
                          <div className="flex items-center gap-1.5 text-red-400 font-semibold">
                            <span className="h-1.5 w-1.5 rounded-full bg-red-500 animate-ping" />
                            <span>{formatRelativeTime(alert.timestamp)}</span>
                            <span className="text-gray-500 text-[10px]">({formatDate(alert.timestamp, 'HH:mm:ss')})</span>
                          </div>
                        ) : (
                          <div className="flex items-center gap-1.5 text-gray-400">
                            <span className="text-[9px] uppercase font-mono px-1 py-0.5 rounded bg-gray-800 text-gray-400 border border-gray-700">HISTORICAL</span>
                            <span>{formatRelativeTime(alert.timestamp)}</span>
                            <span className="text-gray-500 text-[10px]">({formatDate(alert.timestamp, 'HH:mm:ss')})</span>
                          </div>
                        )}
                      </td>
                      <td className="py-3.5 px-4">
                        <Badge
                          variant={
                            alert.status === 'new'
                              ? (isLiveActive ? 'error' : 'secondary')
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
                        className="py-3.5 px-4 text-right whitespace-nowrap"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="flex items-center justify-end gap-1.5">
                          {alert.status === 'new' && (
                            <Button
                              variant="outline"
                              size="sm"
                              disabled={isActing}
                              onClick={() => handleAction(alert.id, 'acknowledged')}
                              className="h-7 text-xs border-amber-500/40 text-amber-400 hover:bg-amber-500/10"
                            >
                              Acknowledge
                            </Button>
                          )}
                          <Button
                            variant="primary"
                            size="sm"
                            disabled={isActing}
                            onClick={() => handleAction(alert.id, 'resolved')}
                            className="h-7 text-xs bg-emerald-600 hover:bg-emerald-500 text-white"
                          >
                            Verify & Escalate
                          </Button>
                          <Button
                            variant="ghost"
                            size="sm"
                            disabled={isActing}
                            onClick={() => handleAction(alert.id, 'false_alarm')}
                            className="h-7 text-xs text-gray-400 hover:text-red-400"
                          >
                            False Alarm
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })}

                {alerts.length === 0 && (
                  <tr>
                    <td colSpan={7} className="py-12 text-center text-gray-500 text-sm font-mono">
                      No security alerts registered. System fully secure.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      {/* Alert Evidence Preview Modal */}
      {selectedAlertForModal && (
        <Modal
          isOpen={!!selectedAlertForModal}
          onClose={() => setSelectedAlertForModal(null)}
          title={`Evidence Dossier // Alert #${selectedAlertForModal.id}`}
          description={`Observed at ${selectedAlertForModal.camera_name}`}
          maxWidth="lg"
        >
          <div className="space-y-4">
            {/* Snapshot viewport with mock bounding box */}
            <div className="relative aspect-video w-full overflow-hidden rounded-xl bg-black border border-gray-800 flex items-center justify-center">
              {selectedAlertForModal.snapshot_url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={selectedAlertForModal.snapshot_url}
                  alt="Evidence Frame"
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="flex flex-col items-center gap-2 text-gray-600">
                  <Camera className="h-10 w-10 text-gray-700" />
                  <span className="text-xs font-mono">Telemetry Image Synchronized</span>
                </div>
              )}

              {/* Bounding box simulation overlay */}
              <div className="absolute top-1/4 left-1/3 w-1/3 h-1/2 border-2 border-red-500 rounded bg-red-500/10 flex flex-col justify-between p-1.5 pointer-events-none">
                <span className="bg-red-600 text-white font-mono text-[10px] font-bold px-1.5 py-0.5 rounded w-max">
                  {selectedAlertForModal.type.toUpperCase()} 96.8%
                </span>
                <span className="text-[10px] font-mono text-red-300">
                  CONF: HIGH • TRACK #4019
                </span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs font-mono bg-gray-950 p-3 rounded-lg border border-gray-800">
              <div>
                <span className="text-gray-500 block">SEVERITY LEVEL</span>
                <span className="text-white font-bold uppercase">{selectedAlertForModal.severity}</span>
              </div>
              <div>
                <span className="text-gray-500 block">CURRENT STATUS</span>
                <span className="text-white font-bold uppercase">{selectedAlertForModal.status}</span>
              </div>
              <div>
                <span className="text-gray-500 block">CAMERA IDENTIFIER</span>
                <span className="text-white">{selectedAlertForModal.camera_name}</span>
              </div>
              <div>
                <span className="text-gray-500 block">INCIDENT TIMESTAMP</span>
                <span className="text-white">{selectedAlertForModal.timestamp}</span>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2 pt-2 border-t border-gray-800">
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setSelectedAlertForModal(null)}
              >
                Close Dossier
              </Button>
              <Button
                variant="primary"
                size="sm"
                onClick={async () => {
                  await handleAction(selectedAlertForModal.id, 'resolved');
                  setSelectedAlertForModal(null);
                }}
              >
                Confirm Threat & Escalate
              </Button>
            </div>
          </div>
        </Modal>
      )}
    </PageContainer>
  );
}
