import * as React from 'react';
import { cn } from '@/lib/utils';
import { AlertSeverity, AlertStatus, IncidentStatus } from '@/lib/types';

export type BadgeVariant =
  | AlertSeverity
  | AlertStatus
  | IncidentStatus
  | 'online'
  | 'offline'
  | 'error'
  | 'default'
  | 'secondary'
  | 'outline';

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: BadgeVariant | string;
  dot?: boolean;
  pulse?: boolean;
}

const variantStyles: Record<string, string> = {
  // Severity
  critical: 'bg-red-600/20 text-red-400 border-red-500/30',
  high: 'bg-amber-600/20 text-amber-400 border-amber-500/30',
  medium: 'bg-sky-600/20 text-sky-400 border-sky-500/30',
  low: 'bg-gray-600/20 text-gray-400 border-gray-500/30',

  // Status
  online: 'bg-emerald-600/20 text-emerald-400 border-emerald-500/30',
  offline: 'bg-gray-600/20 text-gray-400 border-gray-500/30',
  error: 'bg-red-600/20 text-red-400 border-red-500/30',
  new: 'bg-emerald-600/20 text-emerald-400 border-emerald-500/30',
  acknowledged: 'bg-amber-600/20 text-amber-400 border-amber-500/30',
  resolved: 'bg-gray-600/20 text-gray-400 border-gray-500/30',
  closed: 'bg-gray-600/20 text-gray-400 border-gray-500/30',
  false_alarm: 'bg-purple-600/20 text-purple-400 border-purple-500/30',
  open: 'bg-blue-600/20 text-blue-400 border-blue-500/30',
  investigating: 'bg-amber-600/20 text-amber-400 border-amber-500/30',

  // General
  default: 'bg-gray-800 text-gray-200 border-gray-700',
  secondary: 'bg-gray-700/50 text-gray-300 border-gray-600/40',
  outline: 'border-gray-700 text-gray-300 bg-transparent',
};

const dotColors: Record<string, string> = {
  critical: 'bg-red-500',
  error: 'bg-red-500',
  high: 'bg-amber-500',
  acknowledged: 'bg-amber-500',
  investigating: 'bg-amber-500',
  medium: 'bg-sky-400',
  open: 'bg-blue-400',
  online: 'bg-emerald-400',
  new: 'bg-emerald-400',
  false_alarm: 'bg-purple-400',
  low: 'bg-gray-400',
  offline: 'bg-gray-400',
  resolved: 'bg-gray-400',
  closed: 'bg-gray-400',
  default: 'bg-gray-400',
};

export function Badge({
  className,
  variant = 'default',
  dot = false,
  pulse = false,
  children,
  ...props
}: BadgeProps) {
  const normalizedVariant = variant?.toLowerCase() || 'default';
  const style = variantStyles[normalizedVariant] || variantStyles.default;
  const dotColor = dotColors[normalizedVariant] || dotColors.default;

  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium border uppercase tracking-wider select-none',
        style,
        className
      )}
      {...props}
    >
      {dot && (
        <span
          className={cn(
            'h-1.5 w-1.5 rounded-full',
            dotColor,
            pulse && 'animate-pulse'
          )}
        />
      )}
      {children}
    </span>
  );
}
