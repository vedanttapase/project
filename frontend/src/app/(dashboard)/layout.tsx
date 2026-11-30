'use client';

import * as React from 'react';
import { useRouter, usePathname } from 'next/navigation';
import { Sidebar } from '@/components/layout/sidebar';
import { Header } from '@/components/layout/header';
import { AlertNotifier } from '@/components/layout/alert-notifier';
import { useAuth } from '@/lib/hooks/use-auth';
import { Shield, Loader2 } from 'lucide-react';

export default function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const { isAuthenticated, isLoading } = useAuth();
  const router = useRouter();
  const pathname = usePathname();

  React.useEffect(() => {
    if (!isLoading && !isAuthenticated) {
      router.replace('/login');
    }
  }, [isLoading, isAuthenticated, router]);

  // Derive human-friendly title from pathname
  const getHeaderTitle = () => {
    if (pathname === '/') return 'Command Dashboard';
    if (pathname.startsWith('/monitoring')) return 'Live Video Feeds & Detection';
    if (pathname.startsWith('/cameras')) return 'Camera Fleet Management';
    if (pathname.startsWith('/alerts')) return 'Real-time Security Alerts';
    if (pathname.startsWith('/incidents')) return 'Incident Investigation';
    if (pathname.startsWith('/analytics')) return 'Surveillance Analytics & Insights';
    if (pathname.startsWith('/settings')) return 'System Configuration';
    return 'Command Center';
  };

  if (isLoading) {
    return (
      <div className="flex min-h-screen w-full flex-col items-center justify-center bg-gray-950 text-white">
        <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-blue-600/20 border border-blue-500/30 text-blue-500 mb-6 shadow-2xl">
          <Shield className="h-8 w-8 animate-pulse" />
        </div>
        <div className="flex items-center gap-2.5 text-sm font-medium text-gray-300">
          <Loader2 className="h-4 w-4 animate-spin text-blue-500" />
          <span>Authenticating Command Session...</span>
        </div>
        <span className="mt-2 text-xs text-gray-500 font-mono tracking-wider">SURAKSHA NETRA AI</span>
      </div>
    );
  }

  if (!isAuthenticated) {
    return null;
  }

  return (
    <div className="flex min-h-screen w-full bg-gray-950">
      {/* Fixed Left Sidebar */}
      <Sidebar />

      {/* Main Content Area */}
      <div className="flex flex-1 flex-col md:pl-64 min-w-0">
        <Header title={getHeaderTitle()} />
        <AlertNotifier />
        <main className="flex-1 overflow-y-auto bg-gray-950">
          {children}
        </main>
      </div>
    </div>
  );
}
