'use client';

import * as React from 'react';
import {
  Maximize2,
  Minimize2,
  Play,
  Square,
  Camera as CameraIcon,
  RefreshCw,
  ShieldAlert,
  Volume2,
  VolumeX,
  Crosshair,
  Wifi,
  WifiOff,
  Cpu,
} from 'lucide-react';
import { Camera, Detection } from '@/lib/types';
import { wsClient } from '@/lib/ws/client';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';

interface BBoxTrack {
  track_id: number | string;
  confidence: number;
  bbox: number[]; // [x, y, w, h] or [x1, y1, x2, y2]
  class_name?: string;
  type?: string;
}

export interface CCTVViewportProps {
  camera?: Camera;
  autoPlay?: boolean;
  aspectRatio?: 'video' | 'wide' | 'auto';
  showControls?: boolean;
  className?: string;
  onSnapshot?: (dataUrl: string) => void;
}

export function CCTVViewport({
  camera,
  autoPlay = true,
  aspectRatio = 'video',
  showControls = true,
  className,
  onSnapshot,
}: CCTVViewportProps) {
  const containerRef = React.useRef<HTMLDivElement>(null);
  const canvasRef = React.useRef<HTMLCanvasElement>(null);
  const [isPlaying, setIsPlaying] = React.useState(autoPlay);
  const [isFullscreen, setIsFullscreen] = React.useState(false);
  const [fps, setFps] = React.useState<number>(camera?.fps || 30);
  const [latency, setLatency] = React.useState<number>(18);
  const [activeTracks, setActiveTracks] = React.useState<BBoxTrack[]>([]);
  const [lastFrameBase64, setLastFrameBase64] = React.useState<string | null>(null);
  const [streamTime, setStreamTime] = React.useState<string>('');
  const [isMuted, setIsMuted] = React.useState(true);
  const [modelStatus, setModelStatus] = React.useState<{
    yolov8: string;
    bytetrack: string;
    pose: string;
    videomae: string;
    xgboost: string;
    risk: string;
  }>({
    yolov8: 'YOLOv8',
    bytetrack: 'ByteTrack (Active)',
    pose: 'YOLO-Pose',
    videomae: 'Farneback Optical Flow (CPU Fallback)',
    xgboost: 'XGBoost Baseline',
    risk: 'Synthetic Baseline (Experimental - Human Verification Mandated)',
  });

  React.useEffect(() => {
    async function fetchModelStatus() {
      try {
        const { api } = await import('@/lib/api/client');
        const health = await api.get<any>('/health');
        if (health) {
          const modelHealth = health.model_health_statuses || {};
          const vmaeMode = health.models?.videomae?.inference_mode || health.videomae_mode || modelHealth.videomae || 'Farneback Optical Flow (CPU Fallback)';
          const isTransformer = vmaeMode === 'transformer' || vmaeMode === 'Transformer Active' || health.models?.videomae?.transformer_available === true;
          
          const rawYolo = modelHealth.yolov8 || health.models?.person_detector?.readiness || health.models?.person_detector?.status || (health.model_loaded ? 'Ready' : 'Unavailable');
          const rawPose = modelHealth.pose_estimation || health.models?.pose_estimator?.mode || (health.models?.pose_estimator?.active ? 'Enabled' : (health.models?.pose_estimator?.status === 'disabled' ? 'Disabled' : 'BBox Heuristic'));
          const rawByteTrack = modelHealth.bytetrack || 'Active';
          const rawXgb = modelHealth.xgboost || 'Loaded';
          const rawRisk = modelHealth.risk_engine || 'Active';

          setModelStatus({
            yolov8: `YOLOv8 (${rawYolo})`,
            bytetrack: `ByteTrack (${rawByteTrack})`,
            pose: rawPose === 'Enabled' || rawPose === 'yolo_pose' ? 'YOLO-Pose' : rawPose === 'Disabled' || rawPose === 'disabled' ? 'Pose Disabled' : 'BBox Heuristic',
            videomae: isTransformer ? 'Transformer Active' : 'Farneback Optical Flow (CPU Fallback)',
            xgboost: `XGBoost (${rawXgb})`,
            risk: `Risk Engine (${rawRisk}) - Human Verification Mandated`,
          });
        }
      } catch {
        // Use default calibrated values
      }
    }
    fetchModelStatus();
  }, []);

  // Update real-time surveillance clock
  React.useEffect(() => {
    const timer = setInterval(() => {
      const now = new Date();
      setStreamTime(
        now.toISOString().replace('T', ' ').replace('Z', ' UTC')
      );
    }, 100);
    return () => clearInterval(timer);
  }, []);

  // Listen for WebSocket feed frame & detections for this camera
  React.useEffect(() => {
    if (!isPlaying) return;

    // Listen for incoming frame previews
    const unsubFrame = wsClient.subscribe<any>('feed_frame', (payload) => {
      if (!payload) return;
      if (!camera || String(payload.camera_id) === String(camera.id)) {
        if (payload.preview_base64 || payload.jpeg_base64) {
          const b64 = payload.preview_base64 || payload.jpeg_base64;
          setLastFrameBase64(b64.startsWith('data:') ? b64 : `data:image/jpeg;base64,${b64}`);
        }
      }
    });

    // Listen for frame event alias
    const unsubFrameAlias = wsClient.subscribe<any>('frame', (payload) => {
      if (!payload) return;
      if (!camera || String(payload.camera_id) === String(camera.id)) {
        if (payload.jpeg_base64 || payload.preview_base64) {
          const b64 = payload.jpeg_base64 || payload.preview_base64;
          setLastFrameBase64(b64.startsWith('data:') ? b64 : `data:image/jpeg;base64,${b64}`);
        }
      }
    });

    // Listen for detections & bounding boxes
    const unsubDetections = wsClient.subscribe<any>('detections', (payload) => {
      if (!payload) return;
      if (!camera || String(payload.camera_id) === String(camera.id)) {
        if (payload.fps) setFps(payload.fps);
        if (payload.latency_ms) setLatency(payload.latency_ms);
        if (Array.isArray(payload.tracks)) {
          setActiveTracks(payload.tracks);
        }
      }
    });

    // Listen for singular detection events
    const unsubDetection = wsClient.subscribe<any>('detection', (payload) => {
      if (!payload) return;
      if (!camera || String(payload.camera_id) === String(camera.id)) {
        if (payload.bounding_box) {
          const bbox = [
            payload.bounding_box.x,
            payload.bounding_box.y,
            payload.bounding_box.width,
            payload.bounding_box.height,
          ];
          setActiveTracks((prev) => [
            {
              track_id: payload.id?.slice(-4) || 'T1',
              confidence: payload.confidence || 0.95,
              bbox,
              type: payload.type || 'intrusion',
            },
            ...prev.slice(0, 4),
          ]);
        }
      }
    });

    return () => {
      unsubFrame();
      unsubFrameAlias();
      unsubDetections();
      unsubDetection();
    };
  }, [camera, isPlaying]);

  // Canvas drawing loop for bounding boxes and tactical HUD
  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId: number;

    const render = () => {
      const width = canvas.width;
      const height = canvas.height;

      ctx.clearRect(0, 0, width, height);

      if (!isPlaying) return;

      // Draw subtle tactical grid lines
      ctx.strokeStyle = 'rgba(59, 130, 246, 0.07)';
      ctx.lineWidth = 1;
      const gridSize = 40;
      for (let x = 0; x < width; x += gridSize) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
      for (let y = 0; y < height; y += gridSize) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
      }

      // Draw center crosshairs
      const cx = width / 2;
      const cy = height / 2;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx - 16, cy);
      ctx.lineTo(cx + 16, cy);
      ctx.moveTo(cx, cy - 16);
      ctx.lineTo(cx, cy + 16);
      ctx.stroke();

      // Draw active bounding boxes
      activeTracks.forEach((track) => {
        let [x, y, w, h] = track.bbox;

        // If coordinates are normalized (0 to 1), convert to pixel
        if (x <= 1.0 && y <= 1.0 && w <= 1.0 && h <= 1.0) {
          x = x * width;
          y = y * height;
          w = w * width;
          h = h * height;
        } else if (w > 0 && h > 0 && (x + w > width || y + h > height)) {
          // If in image coords (e.g. 1920x1080), rescale to canvas dimensions
          const scaleX = width / 1920;
          const scaleY = height / 1080;
          x = x * scaleX;
          y = y * scaleY;
          w = w * scaleX;
          h = h * scaleY;
        }

        const isThreat = track.type === 'weapon' || track.type === 'intrusion' || track.confidence > 0.85;
        const color = isThreat ? '#ef4444' : '#3b82f6';
        const labelText = `${(track.type || track.class_name || 'PERSON').toUpperCase()} ${(track.confidence * 100).toFixed(0)}%`;
        const idText = `#TRK-${track.track_id}`;

        // Bounding box rectangle
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        // HUD Corner Brackets
        const cornerLen = Math.min(12, w / 4, h / 4);
        ctx.lineWidth = 3;
        ctx.strokeStyle = color;

        // Top Left
        ctx.beginPath();
        ctx.moveTo(x, y + cornerLen);
        ctx.lineTo(x, y);
        ctx.lineTo(x + cornerLen, y);
        ctx.stroke();

        // Top Right
        ctx.beginPath();
        ctx.moveTo(x + w - cornerLen, y);
        ctx.lineTo(x + w, y);
        ctx.lineTo(x + w, y + cornerLen);
        ctx.stroke();

        // Bottom Left
        ctx.beginPath();
        ctx.moveTo(x, y + h - cornerLen);
        ctx.lineTo(x, y + h);
        ctx.lineTo(x + cornerLen, y + h);
        ctx.stroke();

        // Bottom Right
        ctx.beginPath();
        ctx.moveTo(x + w - cornerLen, y + h);
        ctx.lineTo(x + w, y + h);
        ctx.lineTo(x + w, y + h - cornerLen);
        ctx.stroke();

        // Label pill header
        ctx.fillStyle = isThreat ? 'rgba(239, 68, 68, 0.9)' : 'rgba(59, 130, 246, 0.9)';
        const textPadding = 4;
        ctx.font = 'bold 11px monospace';
        const textMetrics = ctx.measureText(`${idText} | ${labelText}`);
        const pillW = textMetrics.width + textPadding * 2 + 6;
        const pillH = 18;
        const pillY = Math.max(0, y - pillH);

        ctx.fillRect(x, pillY, pillW, pillH);

        ctx.fillStyle = '#ffffff';
        ctx.fillText(`${idText} | ${labelText}`, x + textPadding + 3, pillY + 13);
      });

      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);

    return () => cancelAnimationFrame(animId);
  }, [activeTracks, isPlaying]);

  // Adjust canvas resolution to parent size
  React.useEffect(() => {
    const handleResize = () => {
      const canvas = canvasRef.current;
      const container = containerRef.current;
      if (canvas && container) {
        canvas.width = container.clientWidth;
        canvas.height = container.clientHeight;
      }
    };

    handleResize();
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  const toggleFullscreen = () => {
    if (!containerRef.current) return;
    if (!document.fullscreenElement) {
      containerRef.current.requestFullscreen?.().catch(() => {});
      setIsFullscreen(true);
    } else {
      document.exitFullscreen?.().catch(() => {});
      setIsFullscreen(false);
    }
  };

  const handleTakeSnapshot = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
    onSnapshot?.(dataUrl);

    // Provide instant visual trigger / flash effect
    const container = containerRef.current;
    if (container) {
      container.classList.add('brightness-150');
      setTimeout(() => container.classList.remove('brightness-150'), 150);
    }
  };

  const isOnline = camera?.status === 'online' || !camera;

  return (
    <div
      ref={containerRef}
      className={cn(
        'group relative overflow-hidden rounded-xl border border-gray-800 bg-gray-950 select-none transition-all duration-200',
        aspectRatio === 'video' && 'aspect-video',
        aspectRatio === 'wide' && 'aspect-[21/9]',
        className
      )}
    >
      {/* CCTV Background Image / Video Feed */}
      {lastFrameBase64 ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={lastFrameBase64}
          alt={camera?.name || 'Live Surveillance Camera Feed'}
          className={cn(
            'absolute inset-0 h-full w-full object-cover transition-opacity duration-300',
            isPlaying ? 'opacity-100' : 'opacity-40 grayscale'
          )}
        />
      ) : (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-gradient-to-b from-gray-950 via-gray-900 to-gray-950">
          {/* Surveillance Scanlines Overlay */}
          <div className="absolute inset-0 bg-[linear-gradient(to_bottom,rgba(255,255,255,0.03)_50%,transparent_50%)] bg-[size:100%_4px] pointer-events-none" />

          {isOnline ? (
            <div className="flex flex-col items-center gap-3 text-center z-10 px-4">
              <div className="relative flex h-14 w-14 items-center justify-center rounded-2xl bg-blue-600/10 border border-blue-500/20 text-blue-400">
                <Crosshair className="h-7 w-7 animate-pulse text-blue-400" />
                <span className="absolute -top-1 -right-1 flex h-3 w-3">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                  <span className="relative inline-flex rounded-full h-3 w-3 bg-emerald-500" />
                </span>
              </div>
              <div>
                <p className="font-mono text-sm font-semibold tracking-wider text-white uppercase">
                  {camera?.name || 'SURAKSHA PRIMARY PTZ FEED'}
                </p>
                <p className="text-xs text-gray-500 font-mono mt-0.5">
                  STREAM SYNCHRONIZED • AI ENGINE ENGAGED
                </p>
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center gap-3 text-center z-10 px-4 text-red-400">
              <WifiOff className="h-10 w-10 text-red-500/80 animate-pulse" />
              <div>
                <p className="font-mono text-sm font-semibold tracking-wider text-red-300 uppercase">
                  SIGNAL INTERRUPTED // OFFLINE
                </p>
                <p className="text-xs text-gray-500 font-mono mt-0.5">
                  RTSP ENDPOINT UNREACHABLE
                </p>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Real-Time Detection Overlay Canvas */}
      <canvas
        ref={canvasRef}
        className="absolute inset-0 h-full w-full pointer-events-none z-10"
      />

      {/* HUD Header Banner */}
      <div className="absolute top-0 inset-x-0 z-20 flex items-center justify-between p-3 bg-gradient-to-b from-black/80 via-black/40 to-transparent">
        <div className="flex items-center gap-2.5">
          <Badge
            variant={isOnline ? 'online' : 'error'}
            dot
            pulse={isOnline && isPlaying}
            className="font-mono text-[10px] uppercase shadow-lg backdrop-blur-md"
          >
            {isOnline ? (isPlaying ? 'LIVE' : 'PAUSED') : 'OFFLINE'}
          </Badge>
          <span className="font-mono text-xs font-semibold tracking-wide text-white drop-shadow">
            {camera?.name || 'CAM-01 / MAIN PERIMETER'}
          </span>
          <span className="hidden sm:inline-block text-[11px] font-mono text-gray-400 border-l border-white/20 pl-2">
            {camera?.location || 'SECTOR ALPHA'}
          </span>
        </div>

        <div className="flex items-center gap-3">
          {/* Active AI Models HUD Telemetry */}
          <div className="hidden lg:flex items-center gap-1.5 font-mono text-[10px] text-gray-300 bg-black/60 px-2 py-0.5 rounded border border-white/10 backdrop-blur">
            <span className="flex items-center gap-1 text-blue-400 font-semibold">
              <Cpu className="h-3 w-3" />
              <span>{modelStatus.yolov8}</span>
            </span>
            <span className="text-gray-600">•</span>
            <span className="text-cyan-400 font-medium">
              {modelStatus.bytetrack}
            </span>
            <span className="text-gray-600">•</span>
            <span className="text-purple-400 font-medium">
              {modelStatus.pose}
            </span>
            <span className="text-gray-600">•</span>
            <span className="text-amber-300 font-medium">
              VideoMAE: {modelStatus.videomae}
            </span>
            <span className="text-gray-600">•</span>
            <span className="text-orange-400 font-medium">
              {modelStatus.xgboost}
            </span>
            <span className="text-gray-600">•</span>
            <span className="text-emerald-400 font-medium truncate max-w-[200px]" title={modelStatus.risk}>
              {modelStatus.risk}
            </span>
          </div>

          {/* Active threat pill if detections present */}
          {activeTracks.length > 0 && (
            <div className="flex items-center gap-1.5 rounded-md bg-red-600/90 px-2 py-0.5 text-[11px] font-mono font-bold text-white animate-pulse shadow-lg">
              <ShieldAlert className="h-3.5 w-3.5" />
              <span>{activeTracks.length} DETECTED</span>
            </div>
          )}

          <div className="hidden md:flex items-center gap-2 font-mono text-[11px] text-gray-300 bg-black/60 px-2 py-0.5 rounded border border-white/10 backdrop-blur">
            <span className="text-emerald-400 font-semibold">{fps} FPS</span>
            <span>•</span>
            <span className="text-gray-400">{latency}ms</span>
          </div>
        </div>
      </div>

      {/* HUD Footer Banner & Timestamp */}
      <div className="absolute bottom-0 inset-x-0 z-20 flex items-center justify-between p-3 bg-gradient-to-t from-black/90 via-black/40 to-transparent">
        <div className="flex items-center gap-2 text-[11px] font-mono text-gray-400">
          <span className="text-red-500 font-bold animate-pulse">● REC</span>
          <span className="text-gray-300 font-mono tracking-wider">{streamTime}</span>
          <span className="hidden sm:inline-block text-[10px] text-gray-400 border-l border-gray-700 pl-2">
            AI: {modelStatus.yolov8} + {modelStatus.bytetrack} + {modelStatus.pose} + {modelStatus.videomae} + {modelStatus.xgboost} | {modelStatus.risk}
          </span>
        </div>

        {/* Viewport Control Buttons */}
        {showControls && (
          <div className="flex items-center gap-1.5 opacity-90 group-hover:opacity-100 transition-opacity">
            <button
              onClick={() => setIsPlaying(!isPlaying)}
              className="flex h-7 w-7 items-center justify-center rounded bg-gray-900/80 hover:bg-gray-800 text-gray-300 hover:text-white border border-gray-700 backdrop-blur transition-colors"
              title={isPlaying ? 'Pause Feed' : 'Resume Feed'}
              aria-label={isPlaying ? 'Pause Feed' : 'Resume Feed'}
            >
              {isPlaying ? <Square className="h-3 w-3 fill-current" /> : <Play className="h-3 w-3 fill-current" />}
            </button>

            <button
              onClick={handleTakeSnapshot}
              className="flex h-7 w-7 items-center justify-center rounded bg-gray-900/80 hover:bg-gray-800 text-gray-300 hover:text-white border border-gray-700 backdrop-blur transition-colors"
              title="Capture Evidence Snapshot"
              aria-label="Capture Evidence Snapshot"
            >
              <CameraIcon className="h-3.5 w-3.5" />
            </button>

            <button
              onClick={() => setIsMuted(!isMuted)}
              className="flex h-7 w-7 items-center justify-center rounded bg-gray-900/80 hover:bg-gray-800 text-gray-300 hover:text-white border border-gray-700 backdrop-blur transition-colors"
              title={isMuted ? 'Unmute Audio Stream' : 'Mute Audio Stream'}
              aria-label={isMuted ? 'Unmute Audio Stream' : 'Mute Audio Stream'}
            >
              {isMuted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5 text-blue-400" />}
            </button>

            <button
              onClick={toggleFullscreen}
              className="flex h-7 w-7 items-center justify-center rounded bg-gray-900/80 hover:bg-gray-800 text-gray-300 hover:text-white border border-gray-700 backdrop-blur transition-colors"
              title={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
              aria-label={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
            >
              {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
