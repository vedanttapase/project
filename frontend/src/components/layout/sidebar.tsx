'use client';

import * as React from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import {
  Shield,
  LayoutDashboard,
  Eye,
  Camera,
  Bell,
  FileWarning,
  BarChart3,
  Settings,
  Menu,
  X,
  Radio,
  Sliders,
  Terminal,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import { useAlerts } from '@/lib/hooks/use-alerts';

interface NavItem {
  name: string;
  href: string;
  icon: React.ComponentType<{ className?: string }>;
  badgeKey?: 'alerts';
}

const navItems: NavItem[] = [
  { name: 'Dashboard', href: '/', icon: LayoutDashboard },
  { name: 'Live Monitoring', href: '/monitoring', icon: Eye },
  { name: 'Cameras', href: '/cameras', icon: Camera },
  { name: 'Alerts', href: '/alerts', icon: Bell, badgeKey: 'alerts' },
  { name: 'Incidents', href: '/incidents', icon: FileWarning },
  { name: 'Analytics', href: '/analytics', icon: BarChart3 },
  { name: 'Rules', href: '/rules', icon: Sliders },
  { name: 'Audit Logs', href: '/logs', icon: Terminal },
  { name: 'Settings', href: '/settings', icon: Settings },
];

export function Sidebar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = React.useState(false);
  const { total: newAlertsCount } = useAlerts({ status: 'new' });

  // Close mobile sidebar upon route change
  React.useEffect(() => {
    setMobileOpen(false);
  }, [pathname]);

  const sidebarContent = (
    <div className="flex h-full flex-col bg-gray-900 border-r border-gray-800 text-gray-200">
      {/* Brand Header */}
      <div className="flex h-16 shrink-0 items-center justify-between border-b border-gray-800 px-6">
        <Link href="/" className="flex items-center gap-3 group">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600/20 text-blue-500 border border-blue-500/30 group-hover:bg-blue-600 group-hover:text-white transition-all">
            <Shield className="h-5 w-5" />
          </div>
          <div className="flex flex-col">
            <span className="font-bold tracking-wider text-white text-base leading-tight">
              SURAKSHA NETRA
            </span>
            <span className="text-[10px] uppercase tracking-widest text-blue-400 font-semibold flex items-center gap-1">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
              AI Surveillance
            </span>
          </div>
        </Link>
        <button
          onClick={() => setMobileOpen(false)}
          className="md:hidden text-gray-400 hover:text-white p-1 rounded-lg"
          aria-label="Close sidebar"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* Navigation Links */}
      <div className="flex-1 overflow-y-auto px-4 py-6 space-y-1.5">
        <div className="px-3 pb-2 text-[11px] font-semibold uppercase tracking-wider text-gray-500">
          Core Operations
        </div>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive =
            item.href === '/'
              ? pathname === '/'
              : pathname.startsWith(item.href);

          return (
            <Link
              key={item.href}
              href={item.href}
              className={cn(
                'group flex items-center justify-between rounded-lg px-3.5 py-2.5 text-sm font-medium transition-colors',
                isActive
                  ? 'bg-blue-600 text-white shadow-sm font-semibold'
                  : 'text-gray-400 hover:bg-gray-800 hover:text-gray-100'
              )}
            >
              <div className="flex items-center gap-3">
                <Icon
                  className={cn(
                    'h-5 w-5 transition-colors',
                    isActive ? 'text-white' : 'text-gray-400 group-hover:text-gray-200'
                  )}
                />
                <span>{item.name}</span>
              </div>

              {item.badgeKey === 'alerts' && newAlertsCount > 0 && (
                <span
                  className={cn(
                    'ml-auto rounded-full px-2 py-0.5 text-xs font-semibold',
                    isActive
                      ? 'bg-white text-blue-600'
                      : 'bg-red-500/20 text-red-400 border border-red-500/30 animate-pulse'
                  )}
                >
                  {newAlertsCount > 99 ? '99+' : newAlertsCount}
                </span>
              )}
            </Link>
          );
        })}
      </div>

      {/* Bottom Status Panel */}
      <div className="p-4 border-t border-gray-800/80 bg-gray-900/60">
        <div className="flex items-center gap-3 rounded-lg bg-gray-800/60 p-3 border border-gray-800">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
            <Radio className="h-4 w-4 animate-pulse" />
          </div>
          <div className="overflow-hidden">
            <div className="text-xs font-semibold text-white truncate">DEFENSE SHIELD ACTIVE</div>
            <div className="text-[11px] text-gray-400 truncate">Edge Inferencing OK</div>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Mobile Menu Button Floating/Top */}
      <div className="md:hidden fixed top-3 left-3 z-50">
        <button
          onClick={() => setMobileOpen(true)}
          className="flex h-10 w-10 items-center justify-center rounded-lg bg-gray-900 border border-gray-800 text-gray-300 shadow-lg hover:text-white"
          aria-label="Open sidebar"
        >
          <Menu className="h-5 w-5" />
        </button>
      </div>

      {/* Desktop Sidebar */}
      <aside className="hidden md:flex w-64 flex-col fixed inset-y-0 left-0 z-30">
        {sidebarContent}
      </aside>

      {/* Mobile Slide-over Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 md:hidden">
          <div
            className="fixed inset-0 bg-black/80 backdrop-blur-sm animate-fade-in"
            onClick={() => setMobileOpen(false)}
          />
          <div className="fixed inset-y-0 left-0 w-64 max-w-full shadow-2xl animate-slide-in">
            {sidebarContent}
          </div>
        </div>
      )}
    </>
  );
}
