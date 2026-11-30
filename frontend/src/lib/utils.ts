import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { format, formatDistanceToNow, parseISO, isValid } from 'date-fns';
import { AlertSeverity, DetectionType } from '@/lib/types';

/**
 * Merge Tailwind class names without style collisions
 */
export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/**
 * Format ISO date string into human-readable timestamp (e.g., 'Oct 29, 2026 14:30:15')
 */
export function formatDate(dateString: string | Date, formatPattern = 'MMM d, yyyy HH:mm:ss'): string {
  if (!dateString) return '-';
  try {
    const date = typeof dateString === 'string' ? parseISO(dateString) : dateString;
    if (!isValid(date)) return String(dateString);
    return format(date, formatPattern);
  } catch {
    return String(dateString);
  }
}

/**
 * Format ISO date string into relative human time (e.g., '2 minutes ago', 'just now')
 */
export function formatRelativeTime(dateString: string | Date): string {
  if (!dateString) return '-';
  try {
    const date = typeof dateString === 'string' ? parseISO(dateString) : dateString;
    if (!isValid(date)) return String(dateString);
    return formatDistanceToNow(date, { addSuffix: true });
  } catch {
    return String(dateString);
  }
}

/**
 * Get Tailwind color classes for alert severity levels
 */
export function severityColor(severity: AlertSeverity | string): string {
  switch (severity?.toLowerCase()) {
    case 'critical':
      return 'bg-red-600/20 text-red-400 border-red-500/30';
    case 'high':
      return 'bg-amber-600/20 text-amber-400 border-amber-500/30';
    case 'medium':
      return 'bg-sky-600/20 text-sky-400 border-sky-500/30';
    case 'low':
      return 'bg-gray-600/20 text-gray-400 border-gray-500/30';
    default:
      return 'bg-gray-600/20 text-gray-400 border-gray-500/30';
  }
}

/**
 * Get Tailwind color classes for various entity and operational statuses
 */
export function statusColor(status: string): string {
  switch (status?.toLowerCase()) {
    case 'online':
    case 'new':
      return 'bg-emerald-600/20 text-emerald-400 border-emerald-500/30';
    case 'offline':
    case 'resolved':
    case 'closed':
      return 'bg-gray-600/20 text-gray-400 border-gray-500/30';
    case 'error':
    case 'critical':
      return 'bg-red-600/20 text-red-400 border-red-500/30';
    case 'acknowledged':
    case 'investigating':
    case 'open':
      return 'bg-amber-600/20 text-amber-400 border-amber-500/30';
    case 'false_alarm':
      return 'bg-purple-600/20 text-purple-400 border-purple-500/30';
    default:
      return 'bg-gray-600/20 text-gray-400 border-gray-500/30';
  }
}

/**
 * Returns human-readable label for detection types
 */
export function detectionTypeLabel(type: DetectionType | string): string {
  switch (type) {
    case 'intrusion':
      return 'Intrusion';
    case 'fire':
      return 'Fire & Smoke';
    case 'weapon':
      return 'Weapon Detected';
    case 'crowd':
      return 'Crowd Gathering';
    case 'vandalism':
      return 'Vandalism';
    case 'loitering':
      return 'Loitering';
    case 'abandoned_object':
      return 'Abandoned Object';
    default:
      return type ? type.replace(/_/g, ' ') : 'Unknown';
  }
}

/**
 * Returns Lucide icon name for detection types
 */
export function detectionTypeIcon(type: DetectionType | string): string {
  switch (type) {
    case 'intrusion':
      return 'ShieldAlert';
    case 'fire':
      return 'Flame';
    case 'weapon':
      return 'Crosshair';
    case 'crowd':
      return 'Users';
    case 'vandalism':
      return 'AlertOctagon';
    case 'loitering':
      return 'Clock';
    case 'abandoned_object':
      return 'Package';
    default:
      return 'AlertTriangle';
  }
}
