"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { User } from "@/lib/api";

const navigation = [
  { label: "Home", href: "/" },
  { label: "Projects", href: "/projects" },
  {
    label: "Research Study",
    href: "/research/llm-guidance-study",
  },
] as const;

function LogoMark() {
  return (
    <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-violet-400/25 bg-violet-500/10">
      <svg
        viewBox="0 0 32 32"
        fill="none"
        className="h-7 w-7"
        aria-hidden="true"
      >
        <defs>
          <linearGradient
            id="brainGradient"
            x1="5"
            y1="5"
            x2="27"
            y2="27"
            gradientUnits="userSpaceOnUse"
          >
            <stop stopColor="#B05CFF" />
            <stop offset="1" stopColor="#2D9BFF" />
          </linearGradient>
        </defs>

        <path
          d="M15 6c-3 0-5 2-5 4.5-2 .5-3.5 2.2-3.5 4.3 0 1.4.6 2.5 1.6 3.3-.2 2.7 1.8 4.6 4.2 4.6.8 0 1.7-.2 2.7-.8V6Z"
          stroke="url(#brainGradient)"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
        <path
          d="M17 6c3 0 5 2 5 4.5 2 .5 3.5 2.2 3.5 4.3 0 1.4-.6 2.5-1.6 3.3.2 2.7-1.8 4.6-4.2 4.6-.8 0-1.7-.2-2.7-.8V6Z"
          stroke="url(#brainGradient)"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
        <path
          d="M10.5 11h3M9 15h4.5M11 19h2.5M18.5 11h3M18.5 15H23M18.5 19H21"
          stroke="url(#brainGradient)"
          strokeWidth="1.1"
          strokeLinecap="round"
          opacity=".85"
        />
        <circle cx="10" cy="11" r="1" fill="#B05CFF" />
        <circle cx="22" cy="11" r="1" fill="#4D8DFF" />
        <circle cx="9" cy="15" r="1" fill="#B05CFF" />
        <circle cx="23" cy="15" r="1" fill="#4D8DFF" />
      </svg>
    </div>
  );
}

function isActiveRoute(pathname: string, href: string) {
  if (href === "/") {
    return pathname === "/";
  }

  return pathname === href || pathname.startsWith(`${href}/`);
}

export default function Header({ user }: { user: User | null }) {
  const pathname = usePathname();

  const initial = user?.email?.charAt(0).toUpperCase() || "A";

  return (
    <header className="relative z-20 border-b border-white/[0.07] bg-[#080d19]/95">
      <div className="mx-auto flex h-[76px] w-full max-w-[1280px] items-center justify-between gap-6 px-5 sm:px-7 lg:px-9">
        {/* Brand */}
        <Link
          href="/"
          className="flex shrink-0 items-center gap-3 rounded-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400"
          aria-label="EvoMind home"
        >
          <LogoMark />
          <span className="text-[20px] font-semibold tracking-[-0.035em] text-white">
            EvoMind
          </span>
        </Link>

        {/* Navigation */}
        <nav
          className="flex min-w-0 items-center gap-1 sm:gap-2"
          aria-label="Main navigation"
        >
          {navigation.map((item) => {
            const active = isActiveRoute(pathname, item.href);

            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={[
                  "group relative flex h-[76px] items-center px-2 text-[12px] font-medium transition-colors duration-200 sm:px-4 sm:text-[14px]",
                  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-violet-400",
                  active ? "text-white" : "text-slate-400 hover:text-slate-100",
                ].join(" ")}
              >
                <span className="relative z-10 whitespace-nowrap">
                  {item.label}
                </span>

                {/* Active underline, shared by all links */}
                <span
                  aria-hidden="true"
                  className={[
                    "pointer-events-none absolute inset-x-3 bottom-0 h-[2px] rounded-t-full bg-gradient-to-r from-violet-400 to-blue-400 transition-all duration-200",
                    active
                      ? "scale-x-100 opacity-100"
                      : "scale-x-0 opacity-0 group-hover:scale-x-75 group-hover:opacity-60",
                  ].join(" ")}
                />

                {/* Subtle selected background */}
                {active && (
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-x-1 top-1/2 h-9 -translate-y-1/2 rounded-lg bg-white/[0.035]"
                  />
                )}
              </Link>
            );
          })}
        </nav>

        {/* Account */}
        <Link
          href="/account"
          aria-label={user ? `Account: ${user.email}` : "Account"}
          title={user?.email ?? "Account"}
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full border border-sky-300/20 bg-sky-900/35 text-[13px] font-semibold text-sky-100 transition-colors hover:border-sky-300/35 hover:bg-sky-900/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400"
        >
          {initial}
        </Link>
      </div>
    </header>
  );
}
