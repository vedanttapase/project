import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import './globals.css';
import { WebSocketProvider } from '@/lib/hooks/use-websocket';

const inter = Inter({ subsets: ['latin'] });

export const metadata: Metadata = {
  title: 'Suraksha Netra — AI Surveillance Platform',
  description: 'Real-time AI video analytics, threat detection, and automated incident response command center.',
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className={`${inter.className} bg-gray-950 text-gray-100 min-h-screen antialiased`}>
        <WebSocketProvider>
          {children}
        </WebSocketProvider>
      </body>
    </html>
  );
}
