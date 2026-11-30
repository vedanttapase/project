'use client';

import * as React from 'react';
import {
  Camera as CameraIcon,
  Plus,
  Play,
  Square,
  RefreshCw,
  Trash2,
  MapPin,
  Radio,
  Video,
  Grid3X3,
  List,
  AlertCircle,
  Eye,
  CheckCircle,
} from 'lucide-react';
import { PageContainer } from '@/components/layout/page-container';
import { CCTVViewport } from '@/components/cameras/cctv-viewport';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Modal } from '@/components/ui/modal';
import { Skeleton } from '@/components/ui/skeleton';
import { useCameras } from '@/lib/hooks/use-cameras';
import { Camera } from '@/lib/types';
import { cn } from '@/lib/utils';

export default function CamerasPage() {
  const { cameras, isLoading, createCamera, startCamera, stopCamera, restartCamera, deleteCamera } = useCameras({
    per_page: 50,
  });

  const [viewMode, setViewMode] = React.useState<'wall' | 'inventory'>('wall');
  const [statusFilter, setStatusFilter] = React.useState<string>('all');
  const [isAddModalOpen, setIsAddModalOpen] = React.useState(false);
  const [actionLoadingId, setActionLoadingId] = React.useState<string | null>(null);

  // New Camera Form State
  const [newCameraName, setNewCameraName] = React.useState('');
  const [newCameraSource, setNewCameraSource] = React.useState('');
  const [newCameraZone, setNewCameraZone] = React.useState('Perimeter North');
  const [addError, setAddError] = React.useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = React.useState(false);

  // Delete modal state
  const [deleteTarget, setDeleteTarget] = React.useState<Camera | null>(null);

  const filteredCameras = React.useMemo(() => {
    if (statusFilter === 'all') return cameras;
    return cameras.filter((c) => c.status === statusFilter);
  }, [cameras, statusFilter]);

  const handleStart = async (id: string) => {
    setActionLoadingId(id);
    try {
      await startCamera(id);
    } catch (err: any) {
      console.error(err);
    } finally {
      setActionLoadingId(null);
    }
  };

  const handleStop = async (id: string) => {
    setActionLoadingId(id);
    try {
      await stopCamera(id);
    } catch (err: any) {
      console.error(err);
    } finally {
      setActionLoadingId(null);
    }
  };

  const handleAddSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAddError(null);

    if (!newCameraName.trim() || !newCameraSource.trim()) {
      setAddError('Please fill in the camera name and RTSP source path.');
      return;
    }

    setIsSubmitting(true);
    try {
      await createCamera({
        name: newCameraName.trim(),
        source: newCameraSource.trim(),
        zone: newCameraZone.trim(),
      });
      setIsAddModalOpen(false);
      setNewCameraName('');
      setNewCameraSource('');
    } catch (err: any) {
      setAddError(err?.message || 'Failed to register camera device');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDeleteConfirm = async () => {
    if (!deleteTarget) return;
    try {
      await deleteCamera(deleteTarget.id);
      setDeleteTarget(null);
    } catch (err: any) {
      console.error(err);
    }
  };

  return (
    <PageContainer
      title="Camera Fleet Management & Video Wall"
      description="Manage edge RTSP surveillance sources and observe live computer vision streams"
    >
      {/* Top Controls Bar */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-2 border-b border-gray-800/80">
        {/* Status Filters */}
        <div className="flex items-center gap-1.5 p-1 rounded-lg bg-gray-900 border border-gray-800 text-xs font-mono">
          {['all', 'online', 'offline', 'error'].map((s) => (
            <button
              key={s}
              onClick={() => setStatusFilter(s)}
              className={cn(
                'px-3 py-1.5 rounded-md uppercase transition-colors',
                statusFilter === s
                  ? 'bg-blue-600 text-white font-semibold shadow'
                  : 'text-gray-400 hover:text-white'
              )}
            >
              {s} ({s === 'all' ? cameras.length : cameras.filter((c) => c.status === s).length})
            </button>
          ))}
        </div>

        {/* View Switcher & Add Button */}
        <div className="flex items-center gap-3 w-full sm:w-auto justify-between sm:justify-end">
          <div className="flex items-center rounded-lg bg-gray-900 border border-gray-800 p-1">
            <button
              onClick={() => setViewMode('wall')}
              className={cn(
                'flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors',
                viewMode === 'wall' ? 'bg-gray-800 text-white shadow' : 'text-gray-400 hover:text-white'
              )}
            >
              <Grid3X3 className="h-3.5 w-3.5" />
              <span>Video Wall</span>
            </button>
            <button
              onClick={() => setViewMode('inventory')}
              className={cn(
                'flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors',
                viewMode === 'inventory' ? 'bg-gray-800 text-white shadow' : 'text-gray-400 hover:text-white'
              )}
            >
              <List className="h-3.5 w-3.5" />
              <span>Inventory List</span>
            </button>
          </div>

          <Button
            variant="primary"
            size="sm"
            onClick={() => setIsAddModalOpen(true)}
            className="text-xs gap-1.5 font-medium shadow-md shadow-blue-600/20"
          >
            <Plus className="h-4 w-4" />
            Add Camera
          </Button>
        </div>
      </div>

      {isLoading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6 pt-4">
          {[...Array(6)].map((_, i) => (
            <Skeleton key={i} className="aspect-video w-full rounded-xl" />
          ))}
        </div>
      ) : filteredCameras.length === 0 ? (
        <div className="flex flex-col items-center justify-center p-12 text-center rounded-2xl border border-gray-800 bg-gray-900/40">
          <CameraIcon className="h-12 w-12 text-gray-600 mb-3" />
          <h3 className="text-base font-semibold text-white font-mono uppercase">
            No Cameras Located
          </h3>
          <p className="text-xs text-gray-500 max-w-sm mt-1">
            No camera streams matching &quot;{statusFilter}&quot;. Add a camera stream or clear filters.
          </p>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setIsAddModalOpen(true)}
            className="mt-4 text-xs gap-1.5"
          >
            <Plus className="h-3.5 w-3.5" />
            Register Edge Camera
          </Button>
        </div>
      ) : viewMode === 'wall' ? (
        /* Video Wall Grid View */
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6">
          {filteredCameras.map((camera) => {
            const isOnline = camera.status === 'online';
            const isBusy = actionLoadingId === camera.id;

            return (
              <Card
                key={camera.id}
                className="group overflow-hidden border-gray-800 bg-gray-900 shadow-xl hover:border-gray-700 transition-all"
              >
                {/* CCTV Player with real-time canvas bounding box overlay */}
                <div className="relative">
                  <CCTVViewport camera={camera} aspectRatio="video" />
                </div>

                {/* Footer Controls & Metadata */}
                <CardContent className="p-4 space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h4 className="font-semibold text-white text-sm line-clamp-1 group-hover:text-blue-400 transition-colors">
                        {camera.name}
                      </h4>
                      <div className="flex items-center gap-1.5 text-xs text-gray-400 mt-0.5">
                        <MapPin className="h-3 w-3 text-gray-500" />
                        <span>{camera.location}</span>
                      </div>
                    </div>
                    <Badge variant={isOnline ? 'online' : camera.status === 'error' ? 'error' : 'offline'} dot>
                      {camera.status}
                    </Badge>
                  </div>

                  {/* RTSP Stream Source display */}
                  <div className="flex items-center justify-between rounded-lg bg-gray-950/70 border border-gray-800 px-2.5 py-1.5 text-[11px] font-mono text-gray-400">
                    <span className="truncate max-w-[220px]" title={camera.rtsp_url}>
                      {camera.rtsp_url || 'Device Path Undefined'}
                    </span>
                    <Radio className="h-3 w-3 text-gray-600 shrink-0 ml-1" />
                  </div>

                  {/* Stream Control Action Buttons */}
                  <div className="flex items-center justify-between gap-2 pt-2 border-t border-gray-800/80">
                    {isOnline ? (
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={isBusy}
                        onClick={() => handleStop(camera.id)}
                        className="text-xs gap-1.5 h-8 flex-1 text-amber-400 hover:text-amber-300"
                      >
                        <Square className="h-3 w-3 fill-current" />
                        Stop Stream
                      </Button>
                    ) : (
                      <Button
                        variant="primary"
                        size="sm"
                        disabled={isBusy}
                        onClick={() => handleStart(camera.id)}
                        className="text-xs gap-1.5 h-8 flex-1 bg-emerald-600 hover:bg-emerald-500 text-white"
                      >
                        <Play className="h-3 w-3 fill-current" />
                        Start Stream
                      </Button>
                    )}

                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => setDeleteTarget(camera)}
                      className="h-8 w-8 p-0 text-gray-500 hover:text-red-400 hover:bg-red-500/10"
                      title="Delete camera"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      ) : (
        /* Inventory Table View */
        <Card className="border-gray-800 bg-gray-900 shadow-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-gray-800 bg-gray-950/60 font-mono text-xs uppercase tracking-wider text-gray-400">
                <tr>
                  <th className="py-3.5 px-4">Camera ID</th>
                  <th className="py-3.5 px-4">Name</th>
                  <th className="py-3.5 px-4">Zone / Location</th>
                  <th className="py-3.5 px-4">Status</th>
                  <th className="py-3.5 px-4">RTSP Source</th>
                  <th className="py-3.5 px-4">Telemetry</th>
                  <th className="py-3.5 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {filteredCameras.map((camera) => {
                  const isOnline = camera.status === 'online';
                  const isBusy = actionLoadingId === camera.id;

                  return (
                    <tr key={camera.id} className="hover:bg-gray-800/40 transition-colors">
                      <td className="py-3.5 px-4 font-mono text-xs text-gray-400">
                        {camera.id}
                      </td>
                      <td className="py-3.5 px-4 font-medium text-white">
                        {camera.name}
                      </td>
                      <td className="py-3.5 px-4 text-xs text-gray-300">
                        {camera.location}
                      </td>
                      <td className="py-3.5 px-4">
                        <Badge variant={isOnline ? 'online' : camera.status === 'error' ? 'error' : 'offline'} dot>
                          {camera.status}
                        </Badge>
                      </td>
                      <td className="py-3.5 px-4 font-mono text-xs text-gray-400 max-w-xs truncate" title={camera.rtsp_url}>
                        {camera.rtsp_url}
                      </td>
                      <td className="py-3.5 px-4 font-mono text-xs text-gray-400">
                        {camera.resolution} • {camera.fps} FPS
                      </td>
                      <td className="py-3.5 px-4 text-right whitespace-nowrap">
                        <div className="flex items-center justify-end gap-2">
                          {isOnline ? (
                            <Button
                              variant="outline"
                              size="sm"
                              disabled={isBusy}
                              onClick={() => handleStop(camera.id)}
                              className="h-7 text-xs border-amber-500/40 text-amber-400 hover:bg-amber-500/10"
                            >
                              Stop
                            </Button>
                          ) : (
                            <Button
                              variant="primary"
                              size="sm"
                              disabled={isBusy}
                              onClick={() => handleStart(camera.id)}
                              className="h-7 text-xs bg-emerald-600 hover:bg-emerald-500 text-white"
                            >
                              Start
                            </Button>
                          )}
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => setDeleteTarget(camera)}
                            className="h-7 w-7 p-0 text-gray-500 hover:text-red-400"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {/* Add Camera Modal */}
      <Modal
        isOpen={isAddModalOpen}
        onClose={() => {
          if (!isSubmitting) setIsAddModalOpen(false);
        }}
        title="Register New CCTV Stream"
        description="Connect an edge RTSP stream or local webcam capture device to the AI pipeline"
        maxWidth="md"
      >
        <form onSubmit={handleAddSubmit} className="space-y-4">
          {addError && (
            <div className="flex items-center gap-2 rounded-lg border border-red-500/40 bg-red-950/40 p-3 text-xs text-red-300">
              <AlertCircle className="h-4 w-4 shrink-0 text-red-400" />
              <span>{addError}</span>
            </div>
          )}

          <div className="space-y-1.5">
            <label className="block text-xs font-medium uppercase tracking-wider text-gray-400">
              Camera Identifier Name
            </label>
            <Input
              required
              value={newCameraName}
              onChange={(e) => setNewCameraName(e.target.value)}
              placeholder="e.g. North Gate PTZ Camera 02"
              className="bg-gray-800 border-gray-700 text-white text-sm"
            />
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs font-medium uppercase tracking-wider text-gray-400">
              RTSP URL or Device Source
            </label>
            <Input
              required
              value={newCameraSource}
              onChange={(e) => setNewCameraSource(e.target.value)}
              placeholder="rtsp://192.168.1.100:554/live or 0 for local webcam"
              className="bg-gray-800 border-gray-700 text-white text-sm font-mono text-xs"
            />
            <p className="text-[11px] text-gray-500">
              Supports RTSP, HTTP MJPEG, or webcam index (e.g. &quot;0&quot;). Credentials are encrypted at rest with Fernet.
            </p>
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs font-medium uppercase tracking-wider text-gray-400">
              Security Zone / Location
            </label>
            <Input
              value={newCameraZone}
              onChange={(e) => setNewCameraZone(e.target.value)}
              placeholder="e.g. Perimeter North, Server Vault, Gate 3"
              className="bg-gray-800 border-gray-700 text-white text-sm"
            />
          </div>

          <div className="flex items-center justify-end gap-3 pt-3 border-t border-gray-800">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={isSubmitting}
              onClick={() => setIsAddModalOpen(false)}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              variant="primary"
              size="sm"
              loading={isSubmitting}
            >
              Register & Connect
            </Button>
          </div>
        </form>
      </Modal>

      {/* Delete Confirmation Modal */}
      {deleteTarget && (
        <Modal
          isOpen={!!deleteTarget}
          onClose={() => setDeleteTarget(null)}
          title="Delete Camera Stream"
          description="Are you sure you want to disconnect and unregister this camera?"
        >
          <div className="space-y-4">
            <div className="rounded-lg border border-red-900/40 bg-red-950/20 p-3 text-xs text-red-300">
              <p className="font-semibold text-white">{deleteTarget.name}</p>
              <p className="text-gray-400 mt-1">{deleteTarget.location}</p>
            </div>
            <div className="flex items-center justify-end gap-3 pt-2 border-t border-gray-800">
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setDeleteTarget(null)}
              >
                Cancel
              </Button>
              <Button
                variant="danger"
                size="sm"
                onClick={handleDeleteConfirm}
              >
                Confirm Delete
              </Button>
            </div>
          </div>
        </Modal>
      )}
    </PageContainer>
  );
}
