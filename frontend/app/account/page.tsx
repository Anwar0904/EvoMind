"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";

import { API_BASE_URL, User } from "@/lib/api";

export default function AccountPage() {
  const router = useRouter();

  const [user, setUser] = useState<User | null>(null);

  const [loading, setLoading] = useState(true);

  const [loggingOut, setLoggingOut] = useState(false);

  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadUser() {
      try {
        const response = await fetch(`${API_BASE_URL}/api/v1/auth/me`, {
          credentials: "include",
        });

        if (response.status === 401) {
          router.replace("/login");
          return;
        }

        if (!response.ok) {
          setError("Unable to load account information.");
          return;
        }

        const data: User = await response.json();

        setUser(data);
      } catch {
        setError("Unable to connect to the EvoMind API.");
      } finally {
        setLoading(false);
      }
    }

    void loadUser();
  }, [router]);

  async function logout() {
    setLoggingOut(true);
    setError(null);

    try {
      await fetch(`${API_BASE_URL}/api/v1/auth/logout`, {
        method: "POST",
        credentials: "include",
      });

      router.replace("/login");
    } catch {
      setError("Unable to sign out right now.");

      setLoggingOut(false);
    }
  }

  if (loading) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <header className="border-b border-white/[0.05] bg-[#080d18]/95">
          <div className="mx-auto flex h-[72px] max-w-[1240px] items-center px-6 lg:px-8">
            <Link href="/" className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-violet-400/30 bg-violet-500/10 text-sm font-semibold text-violet-300">
                E
              </div>

              <span className="font-semibold tracking-tight">EvoMind</span>
            </Link>
          </div>
        </header>

        <section className="mx-auto max-w-5xl px-6 py-12">
          <div className="animate-pulse">
            <div className="h-3 w-24 rounded bg-violet-400/10" />
            <div className="mt-4 h-10 w-56 rounded bg-white/[0.05]" />
            <div className="mt-3 h-4 w-80 rounded bg-white/[0.035]" />
            <div className="mt-10 h-[280px] rounded-xl border border-white/[0.06] bg-[#0b1120]" />
          </div>
        </section>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      <header className="border-b border-white/[0.05] bg-[#080d18]/95">
        <div className="mx-auto flex h-[72px] max-w-[1240px] items-center justify-between px-6 lg:px-8">
          <Link href="/" className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-violet-400/30 bg-violet-500/10 text-sm font-semibold text-violet-300">
              E
            </div>

            <span className="font-semibold tracking-tight">EvoMind</span>
          </Link>

          <nav className="hidden items-center gap-8 text-xs text-slate-500 md:flex">
            <Link href="/" className="transition hover:text-white">
              Dashboard
            </Link>

            <Link href="/projects" className="transition hover:text-white">
              Projects
            </Link>

            <span className="cursor-default text-slate-700">Models</span>

            <span className="cursor-default text-slate-700">Docs</span>
          </nav>

          <div className="flex h-8 w-8 items-center justify-center rounded-full border border-violet-400/20 bg-violet-500/10 text-[10px] font-semibold text-violet-200">
            A
          </div>
        </div>
      </header>

      <section className="mx-auto w-full max-w-5xl px-6 py-10 sm:py-12">
        <div>
          <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
            Account
          </p>

          <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
            Account Settings
          </h1>

          <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
            Review your signed-in EvoMind identity and manage the current
            authenticated session.
          </p>
        </div>

        {error && (
          <div className="mt-6 rounded-lg border border-rose-400/20 bg-rose-400/[0.06] px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}

        <div className="mt-8 grid gap-6 lg:grid-cols-[1.1fr_0.9fr]">
          <section className="ev-panel p-6 sm:p-8">
            <div className="border-b border-white/[0.06] pb-5">
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                Profile
              </p>

              <h2 className="mt-2 text-lg font-semibold text-white">
                Signed-in Identity
              </h2>

              <p className="mt-1 text-sm leading-6 text-slate-500">
                This information comes directly from your authenticated EvoMind
                account.
              </p>
            </div>

            {user ? (
              <div className="mt-6">
                <div className="flex items-center gap-4">
                  <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-xl border border-violet-400/25 bg-violet-500/10 text-lg font-semibold text-violet-300">
                    {user.email.slice(0, 1).toUpperCase()}
                  </div>

                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium text-white">
                      {user.email}
                    </p>

                    <p className="mt-1 text-xs text-slate-600">
                      Authenticated EvoMind user
                    </p>
                  </div>
                </div>

                <div className="mt-7 grid gap-3 sm:grid-cols-2">
                  <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
                    <p className="text-[10px] uppercase tracking-[0.14em] text-slate-700">
                      Email
                    </p>

                    <p className="mt-2 break-all text-sm text-slate-300">
                      {user.email}
                    </p>
                  </div>

                  <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
                    <p className="text-[10px] uppercase tracking-[0.14em] text-slate-700">
                      Member Since
                    </p>

                    <p className="mt-2 text-sm text-slate-300">
                      {new Date(user.created_at).toLocaleDateString()}
                    </p>
                  </div>
                </div>

                <div className="mt-4 rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
                  <p className="text-[10px] uppercase tracking-[0.14em] text-slate-700">
                    User ID
                  </p>

                  <p className="mt-2 break-all font-mono text-[11px] text-slate-500">
                    {user.id}
                  </p>
                </div>
              </div>
            ) : (
              <div className="mt-6 rounded-lg border border-white/[0.06] bg-white/[0.02] p-4 text-sm text-slate-500">
                Account information is unavailable.
              </div>
            )}
          </section>

          <aside className="space-y-4">
            <section className="ev-panel p-5">
              <p className="text-[10px] font-medium uppercase tracking-[0.16em] text-violet-400">
                Workspace
              </p>

              <h2 className="mt-2 text-lg font-semibold">Research Projects</h2>

              <p className="mt-2 text-sm leading-6 text-slate-500">
                Return to your project workspaces, datasets and experiment
                preparation.
              </p>

              <Link
                href="/projects"
                className="ev-primary-button mt-5 w-full px-5 py-2.5 text-sm font-medium"
              >
                View Projects
                <span>→</span>
              </Link>
            </section>

            <section className="ev-panel p-5">
              <p className="text-[10px] font-medium uppercase tracking-[0.16em] text-slate-600">
                Session
              </p>

              <h2 className="mt-2 text-lg font-semibold">Sign Out</h2>

              <p className="mt-2 text-sm leading-6 text-slate-500">
                End the current authenticated session on this device.
              </p>

              <button
                type="button"
                onClick={logout}
                disabled={loggingOut}
                className="mt-5 inline-flex min-h-11 w-full items-center justify-center rounded-lg border border-rose-400/20 bg-rose-400/[0.04] px-5 py-2.5 text-sm font-medium text-rose-300 transition hover:border-rose-400/35 hover:bg-rose-400/[0.08] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loggingOut ? "Signing out..." : "Sign Out"}
              </button>
            </section>

            <section className="rounded-xl border border-blue-400/10 bg-blue-400/[0.025] p-5">
              <div className="flex gap-3">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-blue-400/10 text-xs font-semibold text-blue-300">
                  i
                </div>

                <div>
                  <p className="text-xs font-medium text-slate-300">
                    Authentication
                  </p>

                  <p className="mt-1 text-xs leading-5 text-slate-600">
                    EvoMind keeps the access token in an HttpOnly cookie rather
                    than exposing it to frontend JavaScript.
                  </p>
                </div>
              </div>
            </section>
          </aside>
        </div>
      </section>
    </main>
  );
}
