"use client";

import { createContext, useContext, useEffect, useState } from "react";
import { usePathname } from "next/navigation";
import type { User } from "@/lib/api";
import { API_BASE_URL } from "@/lib/api";
import { apiFetch } from "@/lib/http";

const SessionContext = createContext<User | null>(null);
export const useSessionUser = () => useContext(SessionContext);

function VerifiedApplication({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [failure, setFailure] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    async function verify() {
      try {
        const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]);
        const response = await apiFetch(`${API_BASE_URL}/api/v1/auth/me`, { signal });
        if (!response.ok) throw new Error("Session unavailable");
        const verified: User = await response.json();
        if (!controller.signal.aborted) { setUser(verified); setFailure(false); }
      } catch {
        if (!controller.signal.aborted) { setUser(null); setFailure(true); }
      }
    }
    void verify();
    return () => controller.abort();
  }, [attempt]);

  if (!user) {
    return <main className="flex min-h-screen items-center justify-center bg-[#070b16] p-6 text-white"><div className="max-w-sm text-center" role="status"><p className="text-sm text-slate-300">{failure ? "Unable to verify your session. Please try again." : "Loading your workspace…"}</p>{failure && <button type="button" className="ev-primary-button mt-5 px-5 py-3" onClick={() => { setFailure(false); setAttempt(value => value + 1); }}>Try Again</button>}</div></main>;
  }
  return <SessionContext.Provider value={user}>{children}</SessionContext.Provider>;
}

export default function AuthBoundary({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  if (["/", "/login", "/register"].includes(pathname)) return children;
  // Prefetched navigation can skip Proxy. Remount the verifier on every path
  // change, including returning from public pages, before exposing private UI.
  return <VerifiedApplication key={pathname}>{children}</VerifiedApplication>;
}
