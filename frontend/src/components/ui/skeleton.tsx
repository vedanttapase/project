import * as React from 'react';
import { cn } from '@/lib/utils';

export interface SkeletonProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: 'text' | 'circular' | 'rectangular' | 'card';
}

export function Skeleton({ className, variant = 'text', ...props }: SkeletonProps) {
  const variantStyles = {
    text: 'h-4 w-full rounded',
    circular: 'rounded-full',
    rectangular: 'rounded-lg',
    card: 'h-48 w-full rounded-xl border border-gray-800',
  };

  return (
    <div
      className={cn(
        'animate-pulse bg-gray-800/80',
        variantStyles[variant],
        className
      )}
      {...props}
    />
  );
}
