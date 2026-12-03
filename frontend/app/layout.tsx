import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'CSV Setup | EvoMind',
  description: 'Upload a CSV and review your prediction target, task, metric and feature types.',
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
