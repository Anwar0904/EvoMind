"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const navigation = [
  {
    label: "Dashboard",
    href: "/",
  },
  {
    label: "Projects",
    href: "/projects",
  },
];

const futureNavigation = ["Experiments", "Models", "Reports"];

function NavIcon({ type }: { type: "dashboard" | "projects" }) {
  if (type === "projects") {
    return (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        className="h-5 w-5"
        aria-hidden="true"
      >
        <path d="M3 7.5h6l2 2H21v9.5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7.5Z" />
        <path d="M3 7.5V5a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v2.5" />
      </svg>
    );
  }

  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      className="h-5 w-5"
      aria-hidden="true"
    >
      <rect x="3" y="3" width="7" height="7" rx="1.5" />
      <rect x="14" y="3" width="7" height="7" rx="1.5" />
      <rect x="3" y="14" width="7" height="7" rx="1.5" />
      <rect x="14" y="14" width="7" height="7" rx="1.5" />
    </svg>
  );
}

export default function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="hidden min-h-screen w-64 shrink-0 border-r border-white/8 bg-[#090d18] lg:flex lg:flex-col">
      <div className="flex h-20 items-center border-b border-white/8 px-6">
        <Link href="/" className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-500/15 ring-1 ring-violet-400/30">
            <span className="text-sm font-semibold text-violet-300">E</span>
          </div>

          <div>
            <div className="text-base font-semibold tracking-tight text-white">
              EvoMind
            </div>

            <div className="text-[11px] uppercase tracking-[0.18em] text-slate-500">
              AutoML Research
            </div>
          </div>
        </Link>
      </div>

      <nav className="flex-1 px-3 py-6">
        <p className="px-3 text-[11px] font-medium uppercase tracking-[0.18em] text-slate-600">
          Workspace
        </p>

        <div className="mt-3 space-y-1">
          {navigation.map((item) => {
            const active =
              item.href === "/"
                ? pathname === "/"
                : pathname.startsWith(item.href);

            return (
              <Link
                key={item.href}
                href={item.href}
                className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition ${
                  active
                    ? "bg-violet-500/12 text-violet-200 ring-1 ring-inset ring-violet-400/10"
                    : "text-slate-400 hover:bg-white/4 hover:text-slate-100"
                }`}
              >
                <NavIcon type={item.href === "/" ? "dashboard" : "projects"} />

                {item.label}
              </Link>
            );
          })}
        </div>

        <p className="mt-8 px-3 text-[11px] font-medium uppercase tracking-[0.18em] text-slate-600">
          Research
        </p>

        <div className="mt-3 space-y-1">
          {futureNavigation.map((item) => (
            <div
              key={item}
              className="flex cursor-not-allowed items-center justify-between rounded-lg px-3 py-2.5 text-sm text-slate-600"
              title="Not available yet"
            >
              <span>{item}</span>

              <span className="rounded border border-white/8 px-1.5 py-0.5 text-[9px] uppercase tracking-wider text-slate-600">
                Soon
              </span>
            </div>
          ))}
        </div>
      </nav>

      <div className="border-t border-white/8 p-4">
        <div className="rounded-xl border border-white/8 bg-white/2.5 p-4">
          <p className="text-xs font-medium text-slate-300">
            Research platform
          </p>

          <p className="mt-1 text-xs leading-5 text-slate-600">
            Controlled, reproducible AutoML experimentation.
          </p>
        </div>
      </div>
    </aside>
  );
}
