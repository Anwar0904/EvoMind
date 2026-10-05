"use client";

import Link from "next/link";

export default function Topbar() {
  return (
    <header className="flex h-20 items-center justify-between border-b border-white/8 bg-[#0c111d]/90 px-5 backdrop-blur lg:px-8">
      <div>
        <p className="text-xs text-slate-500">EvoMind Research Platform</p>
      </div>

      <div className="flex items-center gap-3">
        <div className="hidden items-center gap-2 rounded-full border border-emerald-500/20 bg-emerald-500/5 px-3 py-1.5 text-xs text-emerald-300 sm:flex">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
          System online
        </div>

        <Link
          href="/account"
          className="flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-white/4 text-sm font-medium text-slate-300 transition hover:bg-white/8"
          aria-label="Account"
        >
          A
        </Link>
      </div>
    </header>
  );
}
