"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const items = [
  {
    label: "Dashboard",
    href: "/",
  },
  {
    label: "Projects",
    href: "/projects",
  },
  {
    label: "Experiments",
    href: "/experiments",
  },
  {
    label: "Models",
    href: "/models",
  },
  {
    label: "Datasets",
    href: "/datasets",
  },
  {
    label: "Reports",
    href: "/reports",
  },
  {
    label: "Settings",
    href: "/account",
  },
];

export default function AppSidebar() {
  const pathname = usePathname();

  return (
    <aside
      className="
        hidden
        min-h-screen
        w-[210px]
        shrink-0
        border-r
        border-white/[0.06]
        bg-[#080d18]
        lg:block
      "
    >
      <div
        className="
          flex
          h-16
          items-center
          border-b
          border-white/[0.06]
          px-5
        "
      >
        <Link href="/" className="flex items-center gap-2.5">
          <div
            className="
              flex
              h-8
              w-8
              items-center
              justify-center
              rounded-lg
              border
              border-violet-400/30
              bg-violet-500/12
              text-xs
              font-bold
              text-violet-300
            "
          >
            E
          </div>

          <span className="text-sm font-semibold text-white">EvoMind</span>
        </Link>
      </div>

      <nav className="space-y-1 px-3 py-5">
        {items.map((item) => {
          const active =
            item.href === "/"
              ? pathname === "/"
              : pathname.startsWith(item.href);

          return (
            <Link
              key={item.href}
              href={item.href}
              className={`
                flex
                items-center
                rounded-md
                px-3
                py-2.5
                text-xs
                transition
                ${
                  active
                    ? "bg-violet-600 text-white shadow-[0_8px_25px_rgba(91,45,230,0.18)]"
                    : "text-slate-500 hover:bg-white/[0.035] hover:text-slate-200"
                }
              `}
            >
              {item.label}
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
