'use client';

import * as React from 'react';
import {
  Eye,
  Grid2X2,
  Maximize2,
  Volume2,
  VolumeX,
  Radio,
  Video,
  Shield,
  Layers,
  Camera,
} from 'lucide-react';
import { PageContainer } from '@/components/layout/page-container';
import { CCTVViewport } from '@/components/cameras/cctv-viewport';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { useCameras } from '@/lib/hooks/use-cameras';
import { cn } from '@/lib/utils';

export default function MonitoringWallPage() {
  const { cameras, isLoading } = useCameras({ per_page: 50 });
  const [gridSize, setGridSize] = React.useState<2 | 3 | 4>(2);
  const [activeCameraId, setActiveCameraId] = React.useState<string | null>(null);

  const displayCameras = React.useMemo(() => {
    if (cameras.length > 0) return cameras.slice(0, gridSize === 2 ? 4 : gridSize === 3 ? 9 : 16);
    return [];
  }, [cameras, gridSize]);

  return (
    <PageContainer
      title="Live Tactical Monitoring Wall"
      description="Simultaneous multi-channel computer vision surveillance array with automated target bounding"
    >
      {/* Wall Controls Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-2 border-b border-gray-800">
        <div className="flex items-center gap-2">
          <Badge variant="online" dot pulse className="font-mono text-xs">
            {cameras.filter((c) => c.status === 'online').length} FEEDS ACTIVE
          </Badge>
          <span className="text-xs text-gray-500 font-mono">
            TOTAL CHANNELS: {cameras.length}
          </span>
        </div>

        {/* Grid density buttons */}
        <div className="flex items-center gap-2">
          <span className="text-xs font-mono text-gray-400">GRID LAYOUT:</span>
          <div className="flex items-center rounded-lg bg-gray-900 border border-gray-800 p-1">
            <button
              onClick={() => setGridSize(2)}
              className={cn(
                'px-2.5 py-1 rounded text-xs font-mono transition-colors',
                gridSize === 2 ? 'bg-blue-600 text-white font-bold' : 'text-gray-400 hover:text-white'
              )}
            >
              2x2 (4)
            </button>
            <button
              onClick={() => setGridSize(3)}
              className={cn(
                'px-2.5 py-1 rounded text-xs font-mono transition-colors',
                gridSize === 3 ? 'bg-blue-600 text-white font-bold' : 'text-gray-400 hover:text-white'
              )}
            >
              3x3 (9)
            </button>
          </div>
        </div>
      </div>

      {/* Surveillance Matrix */}
      {displayCameras.length === 0 ? (
        <div className="flex flex-col items-center justify-center p-16 text-center rounded-2xl border border-gray-800 bg-gray-900/40">
          <Camera className="h-12 w-12 text-gray-600 mb-3" />
          <h3 className="text-base font-semibold text-white font-mono uppercase">
            No Video Feeds Currently Streaming
          </h3>
          <p className="text-xs text-gray-500 max-w-sm mt-1">
            Connect cameras on the Cameras management page to activate real-time monitoring channels.
          </p>
        </div>
      ) : (
        <div
          className={cn(
            'grid gap-4',
            gridSize === 2 && 'grid-cols-1 md:grid-cols-2',
            gridSize === 3 && 'grid-cols-1 md:grid-cols-2 lg:grid-cols-3'
          )}
        >
          {displayCameras.map((camera) => (
            <div
              key={camera.id}
              onClick={() => setActiveCameraId(camera.id)}
              className={cn(
                'group relative rounded-xl border border-gray-800 bg-gray-900 overflow-hidden shadow-xl transition-all',
                activeCameraId === camera.id && 'ring-2 ring-blue-500'
              )}
            >
              <CCTVViewport camera={camera} aspectRatio="video" />
            </div>
          ))}
        </div>
      )}
    </PageContainer>
  );
}
