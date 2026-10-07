"use client";

import Link from "@/components/app-link";
import { FormEvent, useState } from "react";
import { API_BASE_URL } from "@/lib/api";

export default function AuthForm({ mode, next, notice }: { mode: "login" | "register"; next: string; notice: string | null }) {
  const register = mode === "register";
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (loading) return;
    setError(null); setLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/auth/${mode}`, {
        method: "POST", credentials: "include", cache: "no-store",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ email, password }),
      });
      if (!response.ok) {
        setError(response.status === 429 ? "Too many attempts. Try again shortly."
          : response.status >= 500 ? "Unable to sign in right now. Please try again."
          : register ? "Unable to create account with these details. Try signing in if you already have an account."
          : "Invalid email or password.");
        return;
      }
      // Full navigation clears the router cache and derives fresh session UI.
      window.location.replace(register ? `/login?${new URLSearchParams({ registered: "1", next })}` : next);
    } catch { setError("Unable to connect to EvoMind. Please try again."); }
    finally { setLoading(false); }
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-[#070b16] px-6 py-12 text-white">
      <div className="w-full max-w-md">
        <Link href="/" className="mb-8 flex items-center justify-center gap-3 text-xl font-semibold"><span className="flex h-10 w-10 items-center justify-center rounded-xl border border-violet-400/30 bg-violet-500/10 text-violet-300">E</span>EvoMind</Link>
        <form onSubmit={submit} className="ev-panel space-y-6 p-7 sm:p-8" aria-busy={loading}>
          <div><h1 className="text-2xl font-semibold">{register ? "Create your account" : "Sign In"}</h1><p className="mt-2 text-sm leading-6 text-slate-400">{register ? "Get started with the EvoMind research prototype." : "Continue to your projects and research."}</p></div>
          {notice && <p role="status" className="text-sm text-violet-200">{notice}</p>}
          <div className="space-y-2"><label htmlFor="email" className="text-sm text-slate-200">Email</label><input id="email" name="email" type="email" autoComplete="email" maxLength={254} required value={email} onChange={e => setEmail(e.target.value)} className="w-full rounded-lg border border-white/15 bg-white/5 p-3 outline-none focus:border-violet-400 focus:ring-2 focus:ring-violet-400/30" /></div>
          <div className="space-y-2"><label htmlFor="password" className="text-sm text-slate-200">Password</label><input id="password" name="password" type="password" autoComplete={register ? "new-password" : "current-password"} minLength={8} maxLength={128} required value={password} onChange={e => setPassword(e.target.value)} aria-describedby={register ? "password-help" : undefined} className="w-full rounded-lg border border-white/15 bg-white/5 p-3 outline-none focus:border-violet-400 focus:ring-2 focus:ring-violet-400/30" />{register && <p id="password-help" className="text-xs text-slate-400">Use 8–128 characters. Choose a unique password.</p>}</div>
          {error && <p role="alert" className="text-sm text-rose-300">{error}</p>}
          <button type="submit" disabled={loading} className="ev-primary-button min-h-11 w-full px-5 py-3 disabled:cursor-wait disabled:opacity-50">{loading ? (register ? "Creating account…" : "Signing in…") : register ? "Create Account" : "Sign In"}</button>
          <p className="text-center text-sm text-slate-400">{register ? "Already have an account? " : "New to EvoMind? "}<Link className="text-violet-300 hover:text-violet-200" href={`${register ? "/login" : "/register"}?${new URLSearchParams({ next })}`}>{register ? "Sign In" : "Create Account"}</Link></p>
        </form>
      </div>
    </main>
  );
}
