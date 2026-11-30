'use client';

import * as React from 'react';
import Link from 'next/link';
import { Camera as CameraIcon, MapPin, Eye, Edit2, Trash2, Video, AlertCircle, Radio } from 'lucide-react';
import { Camera } from '@/lib/types';
import { Card } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Modal } from '@/components/ui/modal';

export interface CameraCardProps {
  camera: Camera;
  onDelete?: (id: string) => Promise<void> | void;
  onEdit?: (camera: Camera) => void;
}

export function CameraCard({ camera, onDelete, onEdit }: CameraCardProps) {
  const [isDeleteModalOpen, setIsDeleteModalOpen] = React.useState(false);
  const [isDeleting, setIsDeleting] = React.useState(false);
  const [deleteError, setDeleteError] = React.useState<string | null>(null);

  const handleDelete = async () => {
    if (!onDelete) return;
    try {
      setIsDeleting(true);
      setDeleteError(null);
      await onDelete(camera.id);
      setIsDeleteModalOpen(false);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to delete camera';
      setDeleteError(msg);
    } finally {
      setIsDeleting(false);
    }
  };

  const getStatusBadgeVariant = (status: Camera['status']) => {
    switch (status) {
      case 'online':
        return 'online';
      case 'error':
        return 'error';
      case 'offline':
      default:
        return 'offline';
    }
  };

  return (
    <>
      <Card className="group flex flex-col overflow-hidden border-gray-800 bg-gray-900 hover:border-gray-700 transition-all duration-200 shadow-md">
        {/* Camera Thumbnail Preview */}
        <div className="relative aspect-video w-full overflow-hidden bg-gray-950 border-b border-gray-800 flex items-center justify-center">
          {/* Subtle surveillance grid pattern */}
          <div className="absolute inset-0 bg-[linear-gradient(to_right,rgba(255,255,255,0.02)_1px,transparent_1px),linear-gradient(to_bottom,rgba(255,255,255,0.02)_1px,transparent_1px)] bg-[size:16px_16px] pointer-events-none" />

          {camera.status === 'online' ? (
            <div className="flex flex-col items-center justify-center text-gray-600 group-hover:text-gray-400 transition-colors">
              <div className="relative">
                <Video className="h-10 w-10 text-gray-500 group-hover:text-blue-400 transition-colors" />
                <span className="absolute -top-1 -right-1 flex h-2.5 w-2.5">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                  <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-emerald-500" />
                </span>
              </div>
              <span className="mt-2 text-xs font-mono uppercase tracking-wider text-gray-500">Live Stream Ready</span>
            </div>
          ) : camera.status === 'error' ? (
            <div className="flex flex-col items-center justify-center text-red-500/70">
              <AlertCircle className="h-10 w-10 text-red-400 mb-1" />
              <span className="text-xs font-mono uppercase tracking-wider text-red-400">Signal Lost</span>
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center text-gray-600">
              <CameraIcon className="h-10 w-10 text-gray-700 mb-1" />
              <span className="text-xs font-mono uppercase tracking-wider text-gray-600">Camera Offline</span>
            </div>
          )}

          {/* Status Badge Overlay (Top Left) */}
          <div className="absolute top-2.5 left-2.5">
            <Badge
              variant={getStatusBadgeVariant(camera.status)}
              dot
              pulse={camera.status === 'online'}
            >
              {camera.status}
            </Badge>
          </div>

          {/* Resolution & FPS Overlay (Bottom Right) */}
          <div className="absolute bottom-2.5 right-2.5 rounded bg-black/70 px-2 py-0.5 text-[11px] font-mono text-gray-300 backdrop-blur border border-white/10">
            {camera.resolution || '1080p'} • {camera.fps || 30} FPS
          </div>
        </div>

        {/* Content & Metadata */}
        <div className="flex flex-1 flex-col p-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h4 className="font-semibold text-white group-hover:text-blue-400 transition-colors line-clamp-1 text-base">
                {camera.name}
              </h4>
              <div className="mt-1 flex items-center gap-1.5 text-xs text-gray-400">
                <MapPin className="h-3.5 w-3.5 text-gray-500 shrink-0" />
                <span className="line-clamp-1">{camera.location || 'Unknown Location'}</span>
              </div>
            </div>
          </div>

          {/* RTSP stream URL display */}
          <div className="mt-3.5 rounded-lg bg-gray-950/60 border border-gray-800/80 px-2.5 py-1.5 flex items-center justify-between text-xs font-mono text-gray-400">
            <span className="truncate max-w-[220px]" title={camera.rtsp_url}>
              {camera.rtsp_url}
            </span>
            <Radio className="h-3 w-3 text-gray-600 shrink-0 ml-1" />
          </div>

          {/* Actions */}
          <div className="mt-4 pt-3 border-t border-gray-800/80 flex items-center justify-between gap-2">
            <Link href={`/cameras/${camera.id}`} className="flex-1">
              <Button variant="secondary" size="sm" className="w-full gap-1.5 text-xs">
                <Eye className="h-3.5 w-3.5 text-blue-400" />
                View Feed
              </Button>
            </Link>

            {onEdit && (
              <Button
                variant="ghost"
                size="sm"
                onClick={() => onEdit(camera)}
                aria-label={`Edit ${camera.name}`}
                className="text-gray-400 hover:text-white h-8 w-8 p-0"
              >
                <Edit2 className="h-3.5 w-3.5" />
              </Button>
            )}

            {onDelete && (
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setIsDeleteModalOpen(true)}
                aria-label={`Delete ${camera.name}`}
                className="text-gray-400 hover:text-red-400 hover:bg-red-500/10 h-8 w-8 p-0"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </Button>
            )}
          </div>
        </div>
      </Card>

      {/* Delete Confirmation Modal */}
      <Modal
        isOpen={isDeleteModalOpen}
        onClose={() => {
          if (!isDeleting) {
            setIsDeleteModalOpen(false);
            setDeleteError(null);
          }
        }}
        title="Delete Camera"
        description="Are you sure you want to delete this camera? This action cannot be undone."
      >
        <div className="space-y-4">
          <div className="rounded-lg border border-red-900/30 bg-red-950/20 p-3.5 text-sm text-red-300">
            <p className="font-semibold text-white">Camera: {camera.name}</p>
            <p className="text-xs text-red-400/80 mt-1">Location: {camera.location}</p>
          </div>

          {deleteError && (
            <div className="rounded-lg border border-red-500/40 bg-red-950/40 p-3 text-xs text-red-300 font-medium">
              {deleteError}
            </div>
          )}

          <div className="flex items-center justify-end gap-3 pt-3 border-t border-gray-800">
            <Button
              variant="secondary"
              size="sm"
              disabled={isDeleting}
              onClick={() => {
                setIsDeleteModalOpen(false);
                setDeleteError(null);
              }}
            >
              Cancel
            </Button>
            <Button
              variant="danger"
              size="sm"
              loading={isDeleting}
              onClick={handleDelete}
            >
              Confirm Delete
            </Button>
          </div>
        </div>
      </Modal>
    </>
  );
}
