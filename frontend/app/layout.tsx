import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import SessionLifecycle from "@/components/session-lifecycle";
import AuthBoundary from "@/components/auth-boundary";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: {
    default: "EvoMind",
    template: "%s | EvoMind",
  },
  description:
    "LLM-guided evolutionary AutoML research platform for machine-learning pipeline discovery and optimization.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full"><SessionLifecycle /><AuthBoundary>{children}</AuthBoundary></body>
    </html>
  );
}
