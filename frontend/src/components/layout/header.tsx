'use client';

import * as React from 'react';
import Link from 'next/link';
import { Search, Bell, LogOut, User, Wifi, WifiOff } from 'lucide-react';
import { useAuth } from '@/lib/hooks/use-auth';
import { useWebSocket } from '@/lib/hooks/use-websocket';
import { useAlerts } from '@/lib/hooks/use-alerts';
import { cn } from '@/lib/utils';

export interface HeaderProps {
  title?: string;
  onSearch?: (query: string) => void;
}

export function Header({ title, onSearch }: HeaderProps) {
  const { user, logout } = useAuth();
  const { isConnected, connectionState } = useWebSocket();
  const { total: newAlertsCount } = useAlerts({ status: 'new' });
  const [userMenuOpen, setUserMenuOpen] = React.useState(false);
  const [searchVal, setSearchVal] = React.useState('');
  const menuRef = React.useRef<HTMLDivElement>(null);

  React.useEffect(() => {
    const handleOutsideClick = (event: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(event.target as Node)) {
        setUserMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutsideClick);
    return () => document.removeEventListener('mousedown', handleOutsideClick);
  }, []);

  const handleSearchChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setSearchVal(e.target.value);
    onSearch?.(e.target.value);
  };

  const getInitials = (name?: string) => {
    if (!name) return 'OP';
    return name
      .split(' ')
      .map((n) => n[0])
      .join('')
      .toUpperCase()
      .slice(0, 2);
  };

  const isReconnecting = connectionState === 'connecting' || connectionState === 'reconnecting';

  return (
    <header className="sticky top-0 z-30 flex h-16 w-full items-center justify-between border-b border-gray-800 bg-gray-900/80 px-6 backdrop-blur transition-all">
      {/* Title & Mobile offset */}
      <div className="flex items-center gap-4 pl-10 md:pl-0">
        {title ? (
          <h1 className="text-lg font-semibold tracking-tight text-white">{title}</h1>
        ) : (
          <div className="text-xs uppercase tracking-wider text-gray-500 font-mono font-medium">
            Command Center
          </div>
        )}
      </div>

      {/* Middle & Right Section */}
      <div className="flex items-center gap-4">
        {/* Search Bar */}
        <div className="relative hidden sm:block w-64 lg:w-80">
          <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-gray-500">
            <Search className="h-4 w-4" />
          </div>
          <input
            type="search"
            value={searchVal}
            onChange={handleSearchChange}
            placeholder="Search cameras, alerts, events..."
            className="h-9 w-full rounded-lg border border-gray-800 bg-gray-800/80 pl-9 pr-4 text-xs text-white placeholder-gray-500 transition-colors focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
          />
        </div>

        {/* WebSocket Connection Status Indicator */}
        <div
          className={cn(
            'flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium border select-none transition-colors',
            isConnected
              ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
              : isReconnecting
              ? 'bg-amber-500/10 text-amber-400 border-amber-500/30'
              : 'bg-red-500/10 text-red-400 border-red-500/30'
          )}
          title={
            isConnected
              ? 'Live WebSocket Connection Active'
              : isReconnecting
              ? 'Attempting Reconnection with Backoff...'
              : 'Disconnected from Surveillance Feed'
          }
        >
          {isConnected ? (
            <>
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500" />
              </span>
              <span className="hidden sm:inline font-mono text-[11px]">ONLINE</span>
              <Wifi className="h-3.5 w-3.5" />
            </>
          ) : isReconnecting ? (
            <>
              <span className="h-2 w-2 rounded-full bg-amber-400 animate-pulse" />
              <span className="hidden sm:inline font-mono text-[11px]">CONNECTING</span>
              <Wifi className="h-3.5 w-3.5 text-amber-400 animate-pulse" />
            </>
          ) : (
            <>
              <span className="h-2 w-2 rounded-full bg-red-500" />
              <span className="hidden sm:inline font-mono text-[11px]">DISCONNECTED</span>
              <WifiOff className="h-3.5 w-3.5" />
            </>
          )}
        </div>

        {/* Notifications Bell */}
        <Link
          href="/alerts"
          className="relative flex h-9 w-9 items-center justify-center rounded-lg border border-gray-800 bg-gray-800/60 text-gray-300 hover:bg-gray-800 hover:text-white transition-colors"
          aria-label="View alerts"
        >
          <Bell className="h-4 w-4" />
          {newAlertsCount > 0 && (
            <span className="absolute -top-1 -right-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-red-600 px-1 text-[10px] font-bold text-white shadow-sm ring-2 ring-gray-950 animate-pulse">
              {newAlertsCount > 99 ? '99+' : newAlertsCount}
            </span>
          )}
        </Link>

        {/* User Avatar & Dropdown */}
        <div className="relative" ref={menuRef}>
          <button
            onClick={() => setUserMenuOpen((prev) => !prev)}
            className="flex items-center gap-2 rounded-lg p-1 text-left text-sm hover:bg-gray-800 transition-colors focus:outline-none"
            aria-expanded={userMenuOpen}
            aria-label="User menu"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600/30 border border-blue-500/40 text-blue-400 font-semibold text-xs">
              {getInitials(user?.name)}
            </div>
            <div className="hidden lg:flex flex-col text-left">
              <span className="text-xs font-semibold text-white leading-tight">
                {user?.name || 'Operator'}
              </span>
              <span className="text-[10px] text-gray-400 uppercase tracking-wider">
                {user?.role || 'Surveillance'}
              </span>
            </div>
          </button>

          {/* User Menu Dropdown */}
          {userMenuOpen && (
            <div className="absolute right-0 mt-2 w-56 rounded-xl border border-gray-800 bg-gray-900 p-1.5 shadow-2xl animate-fade-in z-50">
              <div className="px-3 py-2 border-b border-gray-800">
                <p className="text-xs font-semibold text-white truncate">{user?.name || 'Operator'}</p>
                <p className="text-[11px] text-gray-400 truncate">{user?.email || 'operator@suraksha.local'}</p>
                <span className="mt-1 inline-block rounded bg-blue-500/20 px-1.5 py-0.5 text-[10px] font-medium text-blue-400 border border-blue-500/30 uppercase">
                  Role: {user?.role || 'operator'}
                </span>
              </div>

              <div className="py-1">
                <Link
                  href="/settings"
                  onClick={() => setUserMenuOpen(false)}
                  className="flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs text-gray-300 hover:bg-gray-800 hover:text-white transition-colors"
                >
                  <User className="h-4 w-4 text-gray-400" />
                  Account Settings
                </Link>

                <button
                  onClick={() => {
                    setUserMenuOpen(false);
                    logout();
                  }}
                  className="w-full flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs text-red-400 hover:bg-red-950/40 hover:text-red-300 transition-colors"
                >
                  <LogOut className="h-4 w-4 text-red-400" />
                  Sign Out
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
