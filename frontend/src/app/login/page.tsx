'use client';

import * as React from 'react';
import { useRouter, useSearchParams } from 'next/navigation';
import { Shield, Lock, User, AlertCircle, ArrowRight, ShieldCheck, KeyRound } from 'lucide-react';
import { useAuth } from '@/lib/hooks/use-auth';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';

function LoginForm() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const redirectUrl = searchParams.get('redirect') || '/';
  const { login, isAuthenticated } = useAuth();

  const [username, setUsername] = React.useState('');
  const [password, setPassword] = React.useState('');
  const [error, setError] = React.useState<string | null>(null);
  const [isLoading, setIsLoading] = React.useState(false);

  React.useEffect(() => {
    if (isAuthenticated) {
      router.replace(redirectUrl);
    }
  }, [isAuthenticated, redirectUrl, router]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (!username.trim() || !password) {
      setError('Please provide both username and password.');
      return;
    }

    setIsLoading(true);
    try {
      await login(username.trim(), password);
      router.replace(redirectUrl);
    } catch (err: any) {
      setError(
        err?.message || 'Authentication failed. Please verify credentials.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleQuickFill = (u: string, p: string) => {
    setUsername(u);
    setPassword(p);
  };

  return (
    <div className="relative min-h-screen w-full flex items-center justify-center bg-gray-950 px-4 py-12 overflow-hidden selection:bg-blue-600 selection:text-white">
      {/* Background Surveillance Tactical Grid & Ambience */}
      <div className="absolute inset-0 bg-[linear-gradient(to_right,rgba(255,255,255,0.02)_1px,transparent_1px),linear-gradient(to_bottom,rgba(255,255,255,0.02)_1px,transparent_1px)] bg-[size:32px_32px] pointer-events-none" />
      <div className="absolute top-1/4 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[600px] bg-blue-600/10 rounded-full blur-3xl pointer-events-none" />

      <div className="relative w-full max-w-md space-y-8 z-10">
        {/* Brand Header */}
        <div className="flex flex-col items-center text-center">
          <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-blue-600/20 border border-blue-500/40 text-blue-400 mb-4 shadow-xl backdrop-blur-md">
            <Shield className="h-9 w-9 text-blue-400" />
          </div>

          <h2 className="text-2xl font-bold tracking-wider text-white uppercase font-mono">
            SURAKSHA NETRA
          </h2>
          <div className="mt-1 flex items-center gap-2">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
            <span className="text-xs uppercase tracking-widest text-gray-400 font-mono">
              Control & Surveillance Portal
            </span>
          </div>
          <p className="mt-2 text-xs text-gray-500 max-w-xs">
            Restricted National Security Interface. All terminal accesses are encrypted, audited, and logged.
          </p>
        </div>

        {/* Login Card */}
        <div className="rounded-2xl border border-gray-800 bg-gray-900/90 p-8 shadow-2xl backdrop-blur-xl">
          <form onSubmit={handleSubmit} className="space-y-5">
            {error && (
              <div className="flex items-start gap-3 rounded-lg border border-red-500/40 bg-red-950/40 p-3.5 text-xs text-red-300 font-medium">
                <AlertCircle className="h-4 w-4 text-red-400 shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
            )}

            <div className="space-y-1.5">
              <label
                htmlFor="username"
                className="block text-xs font-medium uppercase tracking-wider text-gray-400"
              >
                Operator Identification / Username
              </label>
              <div className="relative">
                <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3.5 text-gray-500">
                  <User className="h-4 w-4" />
                </div>
                <Input
                  id="username"
                  type="text"
                  required
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="admin or operator"
                  className="pl-10 h-11 bg-gray-800 border-gray-700 text-white placeholder-gray-500 text-sm focus:border-blue-500"
                  autoComplete="username"
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="password"
                className="block text-xs font-medium uppercase tracking-wider text-gray-400"
              >
                Security Passcode
              </label>
              <div className="relative">
                <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3.5 text-gray-500">
                  <Lock className="h-4 w-4" />
                </div>
                <Input
                  id="password"
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••••••"
                  className="pl-10 h-11 bg-gray-800 border-gray-700 text-white placeholder-gray-500 text-sm focus:border-blue-500"
                  autoComplete="current-password"
                />
              </div>
            </div>

            <Button
              type="submit"
              variant="primary"
              loading={isLoading}
              className="w-full h-11 text-sm font-semibold tracking-wide uppercase shadow-lg shadow-blue-600/20"
            >
              Sign In to Command Center
              <ArrowRight className="ml-2 h-4 w-4" />
            </Button>
          </form>

          {/* Quick preset credentials for testing */}
          <div className="mt-6 pt-5 border-t border-gray-800/80">
            <div className="flex items-center gap-2 mb-2 text-gray-500 text-[11px] font-mono uppercase tracking-wider">
              <KeyRound className="h-3 w-3" />
              <span>Operator Fast Presets:</span>
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <button
                type="button"
                onClick={() => handleQuickFill('admin', 'admin123456')}
                className="px-2.5 py-1.5 rounded-lg bg-gray-800/60 hover:bg-gray-800 text-gray-400 hover:text-white border border-gray-700/60 transition-colors text-left font-mono text-[11px]"
              >
                <span className="text-blue-400 font-semibold block">Admin</span>
                admin / admin123456
              </button>
              <button
                type="button"
                onClick={() => handleQuickFill('operator', 'operator123456')}
                className="px-2.5 py-1.5 rounded-lg bg-gray-800/60 hover:bg-gray-800 text-gray-400 hover:text-white border border-gray-700/60 transition-colors text-left font-mono text-[11px]"
              >
                <span className="text-emerald-400 font-semibold block">Operator</span>
                operator / operator123456
              </button>
            </div>
          </div>
        </div>

        {/* Security watermark footer */}
        <div className="text-center">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-mono text-gray-500">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" />
            <span>FIPS 140-3 COMPLIANT • END-TO-END TLS 1.3</span>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function LoginPage() {
  return (
    <React.Suspense fallback={<div className="min-h-screen bg-gray-950 flex items-center justify-center text-gray-500 font-mono text-xs">Loading Security Terminal...</div>}>
      <LoginForm />
    </React.Suspense>
  );
}
