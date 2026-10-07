"use client";

import { apiFetch } from "@/lib/http";

import Link from "@/components/app-link";
import { useSessionUser } from "@/components/auth-boundary";
import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";

import StatusBadge from "@/components/status-badge";
import { API_BASE_URL, Project } from "@/lib/api";

// Initials shown in the top-right avatar (same as the home page).


type SortKey = "newest" | "oldest" | "name";

const primaryButton =
  "inline-flex items-center justify-center gap-2 rounded-xl border border-white/20 bg-linear-to-r from-violet-500 to-blue-500 px-5 text-sm font-semibold text-white shadow-[0_0_32px_rgba(124,92,255,0.4)] transition hover:brightness-110 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-300/70 focus-visible:ring-offset-2 focus-visible:ring-offset-[#05070f]";

const fieldBase =
  "w-full rounded-xl border border-blue-400/25 bg-[#0c1328] text-sm text-white placeholder:text-slate-500 transition focus:border-violet-400/60 focus:outline-none focus:ring-4 focus:ring-violet-500/15";

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

function formatCreated(iso: string) {
  const date = new Date(iso);

  if (Number.isNaN(date.getTime())) {
    return { label: "Unknown date", full: "" };
  }

  const full = date.toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });

  const diff = date.getTime() - Date.now();
  const abs = Math.abs(diff);
  const minute = 60_000;
  const hour = 3_600_000;
  const day = 86_400_000;
  const rtf = new Intl.RelativeTimeFormat("en", { numeric: "auto" });

  if (abs < minute) return { label: "just now", full };
  if (abs < hour)
    return { label: rtf.format(Math.round(diff / minute), "minute"), full };
  if (abs < day)
    return { label: rtf.format(Math.round(diff / hour), "hour"), full };
  if (abs < day * 30)
    return { label: rtf.format(Math.round(diff / day), "day"), full };

  return {
    label: date.toLocaleDateString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
    }),
    full,
  };
}

/* ------------------------------------------------------------------ */
/* Small pieces                                                        */
/* ------------------------------------------------------------------ */

function LogoMark() {
  return (
    <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-violet-400/40 bg-violet-500/10 shadow-[0_0_28px_rgba(124,58,237,0.35)]">
      <svg
        viewBox="0 0 32 32"
        fill="none"
        className="h-7 w-7"
        aria-hidden="true"
      >
        <defs>
          <linearGradient
            id="projectsBrainGradient"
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
          stroke="url(#projectsBrainGradient)"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
        <path
          d="M17 6c3 0 5 2 5 4.5 2 .5 3.5 2.2 3.5 4.3 0 1.4-.6 2.5-1.6 3.3.2 2.7-1.8 4.6-4.2 4.6-.8 0-1.7-.2-2.7-.8V6Z"
          stroke="url(#projectsBrainGradient)"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
        <path
          d="M10.5 11h3M9 15h4.5M11 19h2.5M18.5 11h3M18.5 15H23M18.5 19H21"
          stroke="url(#projectsBrainGradient)"
          strokeWidth="1.1"
          strokeLinecap="round"
          opacity=".85"
        />
      </svg>
    </div>
  );
}

function SearchIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      className="h-4 w-4"
      aria-hidden="true"
    >
      <circle cx="11" cy="11" r="6.5" />
      <path d="m16 16 4 4" />
    </svg>
  );
}

function Chevron() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="pointer-events-none absolute right-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400"
      aria-hidden="true"
    >
      <path d="m6 9 6 6 6-6" />
    </svg>
  );
}

function ProjectCardSkeleton() {
  return (
    <div className="rounded-2xl border border-white/[0.08] bg-[#0b1020]/90 p-5">
      <div className="flex items-start justify-between">
        <div className="h-11 w-11 animate-pulse rounded-xl bg-white/[0.06]" />
        <div className="h-6 w-20 animate-pulse rounded-full bg-white/[0.06]" />
      </div>
      <div className="mt-5 h-5 w-2/3 animate-pulse rounded bg-white/[0.07]" />
      <div className="mt-3 h-3.5 w-full animate-pulse rounded bg-white/[0.05]" />
      <div className="mt-2 h-3.5 w-4/5 animate-pulse rounded bg-white/[0.05]" />
      <div className="mt-6 flex items-center justify-between border-t border-white/[0.06] pt-4">
        <div className="h-3 w-28 animate-pulse rounded bg-white/[0.05]" />
        <div className="h-3 w-20 animate-pulse rounded bg-white/[0.05]" />
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export default function ProjectsPage() {
  const sessionUser = useSessionUser();
  const router = useRouter();
  const searchRef = useRef<HTMLInputElement>(null);

  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [sort, setSort] = useState<SortKey>("newest");

  useEffect(() => {
    async function loadProjects() {
      try {
        const response = await apiFetch(`${API_BASE_URL}/api/v1/projects`, {
          credentials: "include",
        });

        if (response.status === 401) {
          router.replace("/login");
          return;
        }

        if (!response.ok) {
          setError("Unable to load projects.");
          return;
        }

        const data: Project[] = await response.json();

        setProjects(data);
      } catch {
        setError("Unable to connect to the EvoMind API.");
      } finally {
        setLoading(false);
      }
    }

    loadProjects();
  }, [router, reloadKey]);

  // Press "/" anywhere to jump to search.
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null;
      const typing =
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.tagName === "SELECT" ||
        target?.isContentEditable;

      if (event.key === "/" && !typing) {
        event.preventDefault();
        searchRef.current?.focus();
      }
    }

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  function retry() {
    setError(null);
    setLoading(true);
    setReloadKey((key) => key + 1);
  }

  function clearFilters() {
    setQuery("");
    setStatusFilter("all");
  }

  const statusCounts = useMemo(() => {
    const counts = new Map<string, number>();

    projects.forEach((project) => {
      const key = project.status.toLowerCase();
      counts.set(key, (counts.get(key) ?? 0) + 1);
    });

    return Array.from(counts.entries());
  }, [projects]);

  const visibleProjects = useMemo(() => {
    const q = query.trim().toLowerCase();

    const filtered = projects.filter((project) => {
      const matchesStatus =
        statusFilter === "all" || project.status.toLowerCase() === statusFilter;

      const matchesQuery =
        !q ||
        project.name.toLowerCase().includes(q) ||
        (project.description ?? "").toLowerCase().includes(q);

      return matchesStatus && matchesQuery;
    });

    return [...filtered].sort((a, b) => {
      if (sort === "name") return a.name.localeCompare(b.name);

      const diff =
        new Date(a.created_at).getTime() - new Date(b.created_at).getTime();

      return sort === "oldest" ? diff : -diff;
    });
  }, [projects, query, statusFilter, sort]);

  const isFiltered = query.trim() !== "" || statusFilter !== "all";
  const hasProjects = !loading && !error && projects.length > 0;

  const countLabel = loading
    ? "Loading projects..."
    : isFiltered
      ? `Showing ${visibleProjects.length} of ${projects.length} ${
          projects.length === 1 ? "project" : "projects"
        }`
      : `${projects.length} ${projects.length === 1 ? "project" : "projects"}`;

  return (
    <main
      className="relative min-h-screen overflow-hidden bg-[#05070f] text-white"
      style={{
        backgroundImage:
          "radial-gradient(ellipse 55% 45% at 90% 0%, rgba(91,50,200,0.22), transparent 70%), radial-gradient(ellipse 45% 35% at 0% 0%, rgba(40,50,140,0.2), transparent 70%)",
      }}
    >
      {/* Header */}
      <header className="relative z-20 border-b border-white/[0.06]">
        <div className="mx-auto flex h-20 w-full max-w-[1240px] items-center px-6 lg:px-8">
          <Link href="/" className="flex items-center gap-3">
            <LogoMark />
            <span className="text-2xl font-bold tracking-tight text-white">
              EvoMind
            </span>
          </Link>

          <div className="ml-auto flex items-center gap-8 lg:gap-12">
            <nav className="hidden items-center gap-8 text-[15px] text-slate-300 md:flex lg:gap-10">
              <Link href="/projects" className="transition hover:text-white">
                Dashboard
              </Link>

              <Link
                href="/projects"
                aria-current="page"
                className="relative text-white after:absolute after:-bottom-[27px] after:left-0 after:h-0.5 after:w-full after:rounded-full after:bg-linear-to-r after:from-violet-400 after:to-blue-400"
              >
                Projects
              </Link>

              <Link
                href="/research/llm-guidance-study"
                className="transition hover:text-white"
              >
                Research Study
              </Link>
            </nav>

            <Link
              href="/research/llm-guidance-study"
              className="text-xs text-violet-300 md:hidden"
            >
              Research Study
            </Link>

            <Link
              href="/account"
              aria-label="Account"
              className="flex h-10 w-10 items-center justify-center rounded-full border border-sky-300/20 bg-sky-900/50 text-sm font-semibold text-sky-100 transition hover:bg-sky-900/70"
            >
              {sessionUser?.email.slice(0, 1).toUpperCase()}
            </Link>
          </div>
        </div>
      </header>

      <section className="relative z-10 mx-auto w-full max-w-[1240px] px-6 py-10 lg:px-8 lg:py-12">
        {/* Title row */}
        <div className="flex flex-col gap-6 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">
              Projects
            </h1>

            <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-400 sm:text-base">
              Manage machine-learning research workspaces, versioned datasets,
              and experiment preparation.
            </p>
          </div>

          <Link
            href="/projects/new"
            className={`${primaryButton} h-12 shrink-0`}
          >
            <span className="text-xl font-light leading-none">+</span>
            Create New Project
          </Link>
        </div>

        {/* Toolbar */}
        {hasProjects && (
          <div className="mt-8 rounded-2xl border border-white/[0.08] bg-[#0b1020]/80 p-4 shadow-[0_0_60px_-30px_rgba(124,92,255,0.5)] backdrop-blur sm:p-5">
            <div className="flex flex-col gap-3 lg:flex-row">
              <div className="relative flex-1">
                <label htmlFor="project-search" className="sr-only">
                  Search projects
                </label>

                <span className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-500">
                  <SearchIcon />
                </span>

                <input
                  id="project-search"
                  ref={searchRef}
                  type="search"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Search by name or description"
                  className={`${fieldBase} h-11 pl-10 pr-12 [&::-webkit-search-cancel-button]:hidden`}
                />

                {query ? (
                  <button
                    type="button"
                    onClick={() => setQuery("")}
                    aria-label="Clear search"
                    className="absolute right-2.5 top-1/2 flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white/10 hover:text-white"
                  >
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                      className="h-4 w-4"
                      aria-hidden="true"
                    >
                      <path d="m7 7 10 10M17 7 7 17" />
                    </svg>
                  </button>
                ) : (
                  <kbd className="pointer-events-none absolute right-3 top-1/2 hidden -translate-y-1/2 rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[11px] text-slate-500 sm:block">
                    /
                  </kbd>
                )}
              </div>

              <div className="relative lg:w-56">
                <label htmlFor="project-sort" className="sr-only">
                  Sort projects
                </label>

                <select
                  id="project-sort"
                  value={sort}
                  onChange={(event) => setSort(event.target.value as SortKey)}
                  className={`${fieldBase} h-11 appearance-none px-4 pr-10`}
                >
                  <option value="newest">Newest first</option>
                  <option value="oldest">Oldest first</option>
                  <option value="name">Name A–Z</option>
                </select>

                <Chevron />
              </div>
            </div>

            {statusCounts.length > 1 && (
              <div
                className="mt-4 flex flex-wrap items-center gap-2"
                role="group"
                aria-label="Filter by status"
              >
                {[["all", projects.length] as const, ...statusCounts].map(
                  ([key, count]) => {
                    const active = statusFilter === key;

                    return (
                      <button
                        key={key}
                        type="button"
                        aria-pressed={active}
                        onClick={() => setStatusFilter(key)}
                        className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium capitalize transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400/60 ${
                          active
                            ? "border-violet-400/40 bg-violet-500/20 text-violet-100"
                            : "border-white/10 bg-white/[0.03] text-slate-400 hover:border-white/20 hover:text-white"
                        }`}
                      >
                        {key}
                        <span
                          className={`rounded-full px-1.5 py-0.5 text-[10px] leading-none ${
                            active
                              ? "bg-violet-400/25 text-violet-100"
                              : "bg-white/[0.06] text-slate-500"
                          }`}
                        >
                          {count}
                        </span>
                      </button>
                    );
                  },
                )}
              </div>
            )}
          </div>
        )}

        {/* Count line */}
        <div className="mt-6 flex items-center justify-between border-b border-white/[0.06] pb-4">
          <p className="text-sm text-slate-400" aria-live="polite">
            {countLabel}
          </p>

          {hasProjects && isFiltered && (
            <button
              type="button"
              onClick={clearFilters}
              className="text-xs font-medium text-violet-300 transition hover:text-violet-200"
            >
              Clear filters
            </button>
          )}
        </div>

        {/* Error */}
        {error && (
          <div
            role="alert"
            className="mt-6 flex flex-col gap-4 rounded-2xl border border-rose-400/20 bg-rose-400/[0.06] p-5 sm:flex-row sm:items-center sm:justify-between"
          >
            <div className="flex items-start gap-3">
              <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-rose-400/25 bg-rose-400/10 text-rose-300">
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="h-4 w-4"
                  aria-hidden="true"
                >
                  <path d="M12 8v5M12 16.5v.01" />
                  <path d="M10.3 4.2 2.9 17a2 2 0 0 0 1.7 3h14.8a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0Z" />
                </svg>
              </div>

              <div>
                <p className="text-sm font-medium text-rose-200">{error}</p>
                <p className="mt-1 text-sm text-rose-300/70">
                  Check your connection and try again.
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={retry}
              className="inline-flex h-10 shrink-0 items-center justify-center rounded-xl border border-rose-300/25 bg-rose-400/10 px-4 text-sm font-medium text-rose-100 transition hover:bg-rose-400/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-300/60"
            >
              Try again
            </button>
          </div>
        )}

        {/* Loading */}
        {loading && (
          <div className="mt-6 grid gap-5 lg:grid-cols-2 xl:grid-cols-3">
            {[1, 2, 3].map((item) => (
              <ProjectCardSkeleton key={item} />
            ))}
          </div>
        )}

        {/* Empty */}
        {!loading && !error && projects.length === 0 && (
          <div className="mt-8 rounded-2xl border border-white/[0.08] bg-[#0b1020]/80 px-6 py-16 text-center shadow-[0_0_80px_-30px_rgba(124,92,255,0.5)]">
            <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl border border-violet-400/25 bg-violet-500/10 shadow-[0_0_30px_rgba(139,92,246,0.25)]">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-6 w-6 text-violet-300"
                aria-hidden="true"
              >
                <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z" />
                <path d="M12 11v4M10 13h4" />
              </svg>
            </div>

            <h2 className="mt-5 text-lg font-semibold">No projects yet</h2>

            <p className="mx-auto mt-2 max-w-md text-sm leading-6 text-slate-400">
              Create your first EvoMind research project and begin with a
              versioned tabular dataset.
            </p>

            <Link href="/projects/new" className={`${primaryButton} mt-7 h-11`}>
              Create project
            </Link>
          </div>
        )}

        {/* No results for current filters */}
        {hasProjects && visibleProjects.length === 0 && (
          <div className="mt-8 rounded-2xl border border-dashed border-white/10 px-6 py-14 text-center">
            <h2 className="text-base font-semibold">No matching projects</h2>

            <p className="mx-auto mt-2 max-w-sm text-sm leading-6 text-slate-400">
              Nothing matches your search or filter. Try a different keyword or
              clear the filters.
            </p>

            <button
              type="button"
              onClick={clearFilters}
              className="mt-5 inline-flex h-10 items-center justify-center rounded-xl border border-white/10 bg-white/[0.04] px-4 text-sm font-medium text-white transition hover:bg-white/[0.08]"
            >
              Clear filters
            </button>
          </div>
        )}

        {/* Project cards */}
        {hasProjects && visibleProjects.length > 0 && (
          <div className="mt-6 grid gap-5 lg:grid-cols-2 xl:grid-cols-3">
            {visibleProjects.map((project) => {
              const created = formatCreated(project.created_at);

              return (
                <Link
                  key={project.id}
                  href={`/projects/${project.id}`}
                  className="group flex flex-col rounded-2xl border border-white/[0.08] bg-[#0b1020]/90 p-5 transition duration-200 hover:-translate-y-0.5 hover:border-violet-400/30 hover:shadow-[0_16px_48px_-16px_rgba(124,92,255,0.4)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400/60"
                >
                  <div className="flex items-start justify-between gap-4">
                    <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-violet-400/25 bg-linear-to-br from-violet-500/25 to-blue-500/20 text-base font-semibold text-violet-100">
                      {project.name.slice(0, 1).toUpperCase()}
                    </div>

                    <StatusBadge status={project.status} />
                  </div>

                  <h2 className="mt-5 truncate text-lg font-semibold transition group-hover:text-violet-200">
                    {project.name}
                  </h2>

                  <p className="mt-2 line-clamp-2 min-h-12 text-sm leading-6 text-slate-400">
                    {project.description ?? "No description provided."}
                  </p>

                  <div className="mt-6 flex items-center justify-between border-t border-white/[0.06] pt-4">
                    <span
                      className="text-xs text-slate-500"
                      title={created.full || undefined}
                    >
                      Created {created.label}
                    </span>

                    <span className="inline-flex items-center gap-1 text-xs font-medium text-violet-300">
                      Open project
                      <span
                        aria-hidden="true"
                        className="transition-transform group-hover:translate-x-0.5"
                      >
                        →
                      </span>
                    </span>
                  </div>
                </Link>
              );
            })}
          </div>
        )}
      </section>
    </main>
  );
}
