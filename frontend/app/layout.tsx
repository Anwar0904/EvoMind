import type { Metadata } from "next";
import "./globals.css";
import SessionLifecycle from "@/components/session-lifecycle";
import AuthBoundary from "@/components/auth-boundary";

export const metadata: Metadata = {
  title: {
    default: "EvoMind",
    template: "%s | EvoMind",
  },
  description:
    "An LLM-guided evolutionary framework for studying supervised machine-learning pipeline discovery and optimization.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full"><SessionLifecycle /><AuthBoundary>{children}</AuthBoundary></body>
    </html>
  );
}
