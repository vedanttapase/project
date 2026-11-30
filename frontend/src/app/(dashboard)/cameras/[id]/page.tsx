'use client';

import * as React from 'react';
import { useParams, useRouter } from 'next/navigation';
import Link from 'next/link';
import {
  ArrowLeft,
  Camera,
  Play,
  Square,
  RefreshCw,
  MapPin,
  Radio,
  Sliders,
  Shield,
  Activity,
  Trash2,
} from 'lucide-react';
import { PageContainer } from '@/components/layout/page-container';
import { CCTVViewport } from '@/components/cameras/cctv-viewport';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { useCamera, useCameras } from '@/lib/hooks/use-cameras';
import { useDetections } from '@/lib/hooks/use-detections';
import { formatDate, formatRelativeTime } from '@/lib/utils';

export default function CameraDetailPage() {
  const params = useParams();
  const router = useRouter();
  const cameraId = params?.id as string;

  const { camera, isLoading, error } = useCamera(cameraId);
  const { startCamera, stopCamera, deleteCamera } = useCameras();
  const { detections } = useDetections({ camera_id: cameraId, per_page: 20 });

  const [isActing, setIsActing] = React.useState(false);

  const handleStart = async () => {
    if (!cameraId) return;
    setIsActing(true);
    try {
      await startCamera(cameraId);
    } finally {
      setIsActing(false);
    }
  };

  const handleStop = async () => {
    if (!cameraId) return;
    setIsActing(true);
    try {
      await stopCamera(cameraId);
    } finally {
      setIsActing(false);
    }
  };

  const handleDelete = async () => {
    if (!cameraId || !confirm('Permanently remove this camera?')) return;
    try {
      await deleteCamera(cameraId);
      router.push('/cameras');
    } catch (e) {
      console.error(e);
    }
  };

  const isOnline = camera?.status === 'online';

  return (
    <PageContainer
      title={camera?.name || `Camera Feed #${cameraId}`}
      description={`Location: ${camera?.location || 'Sector 1'} • RTSP Feed Telemetry`}
    >
      <div className="flex items-center justify-between pb-2 border-b border-gray-800">
        <Link href="/cameras">
          <Button variant="ghost" size="sm" className="text-xs text-gray-400 hover:text-white gap-1.5">
            <ArrowLeft className="h-4 w-4" />
            Back to Camera Wall
          </Button>
        </Link>

        <div className="flex items-center gap-2">
          {isOnline ? (
            <Button
              variant="secondary"
              size="sm"
              disabled={isActing}
              onClick={handleStop}
              className="text-xs text-amber-400 gap-1.5"
            >
              <Square className="h-3 w-3 fill-current" />
              Stop Stream
            </Button>
          ) : (
            <Button
              variant="primary"
              size="sm"
              disabled={isActing}
              onClick={handleStart}
              className="text-xs bg-emerald-600 hover:bg-emerald-500 text-white gap-1.5"
            >
              <Play className="h-3 w-3 fill-current" />
              Start Stream
            </Button>
          )}

          <Button
            variant="ghost"
            size="sm"
            onClick={handleDelete}
            className="text-xs text-gray-500 hover:text-red-400 hover:bg-red-500/10"
          >
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Main Viewport */}
        <div className="lg:col-span-2 space-y-4">
          <Card className="border-gray-800 bg-gray-900 shadow-2xl overflow-hidden">
            <CardContent className="p-0">
              <CCTVViewport camera={camera} aspectRatio="video" />
            </CardContent>
          </Card>

          {/* Camera Telemetry Specs */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="rounded-xl border border-gray-800 bg-gray-900 p-3 font-mono text-xs">
              <span className="text-gray-500 block uppercase">Operational Status</span>
              <Badge variant={isOnline ? 'online' : 'offline'} dot className="mt-1">
                {camera?.status || 'offline'}
              </Badge>
            </div>
            <div className="rounded-xl border border-gray-800 bg-gray-900 p-3 font-mono text-xs">
              <span className="text-gray-500 block uppercase">Resolution</span>
              <span className="text-white font-semibold mt-1 block">{camera?.resolution || '1080p'}</span>
            </div>
            <div className="rounded-xl border border-gray-800 bg-gray-900 p-3 font-mono text-xs">
              <span className="text-gray-500 block uppercase">Frame Rate</span>
              <span className="text-white font-semibold mt-1 block">{camera?.fps || 30} FPS</span>
            </div>
            <div className="rounded-xl border border-gray-800 bg-gray-900 p-3 font-mono text-xs">
              <span className="text-gray-500 block uppercase">Zone Group</span>
              <span className="text-white font-semibold mt-1 block truncate">{camera?.location || 'Perimeter'}</span>
            </div>
          </div>
        </div>

        {/* Live Detections Stream for this Camera */}
        <div className="space-y-4">
          <Card className="border-gray-800 bg-gray-900 shadow-xl">
            <CardHeader className="py-3 px-4 border-b border-gray-800">
              <CardTitle className="text-sm font-semibold font-mono tracking-wide uppercase flex items-center gap-2">
                <Activity className="h-4 w-4 text-blue-400" />
                Recent Detections on this Node
              </CardTitle>
            </CardHeader>
            <CardContent className="p-4 space-y-2 max-h-[500px] overflow-y-auto">
              {detections.map((det) => (
                <div
                  key={det.id}
                  className="flex items-center justify-between p-2.5 rounded-lg bg-gray-950 border border-gray-800/80 text-xs font-mono"
                >
                  <div className="flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full bg-blue-500" />
                    <span className="text-white font-medium uppercase">{det.type}</span>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="text-emerald-400 font-semibold">
                      {(det.confidence * 100).toFixed(0)}%
                    </span>
                    <span className="text-gray-500">{formatRelativeTime(det.timestamp)}</span>
                  </div>
                </div>
              ))}

              {detections.length === 0 && (
                <p className="text-center py-10 text-gray-500 text-xs font-mono">
                  No active detections on this camera channel.
                </p>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </PageContainer>
  );
}
