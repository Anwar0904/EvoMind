"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";

import StatusBadge from "@/components/status-badge";
import { API_BASE_URL, Project } from "@/lib/api";

export default function ProjectsPage() {
  const router = useRouter();

  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadProjects() {
      try {
        const response = await fetch(`${API_BASE_URL}/api/v1/projects`, {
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
  }, [router]);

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

            <Link href="/projects" className="text-white">
              Projects
            </Link>

            <Link href="/research/llm-guidance-study" className="transition hover:text-white">
              Research Study
            </Link>

            <span className="cursor-default text-slate-700">Models</span>

            <span className="cursor-default text-slate-700">Docs</span>
          </nav>

          <Link href="/research/llm-guidance-study" className="text-xs text-violet-300 md:hidden">Research Study</Link>

          <Link
            href="/account"
            className="flex h-8 w-8 items-center justify-center rounded-full border border-blue-300/15 bg-blue-400/10 text-[10px] font-semibold text-blue-200"
          >
            A
          </Link>
        </div>
      </header>

      <section className="mx-auto w-full max-w-[1240px] px-6 py-10 lg:px-8">
        <div className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
              Workspace
            </p>

            <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
              Projects
            </h1>

            <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-500">
              Manage machine-learning research workspaces, versioned datasets,
              and experiment preparation.
            </p>
          </div>

          <Link
            href="/projects/new"
            className="ev-primary-button min-h-11 px-5 py-2.5 text-sm font-medium"
          >
            <span className="text-lg leading-none">+</span>
            Create New Project
          </Link>
        </div>

        <div className="mt-8 flex items-center justify-between border-b border-white/[0.06] pb-4">
          <p className="text-sm text-slate-500">
            {loading
              ? "Loading projects..."
              : `${projects.length} ${
                  projects.length === 1 ? "project" : "projects"
                }`}
          </p>
        </div>

        {error && (
          <div className="mt-6 rounded-xl border border-rose-400/20 bg-rose-400/[0.06] p-4 text-sm text-rose-300">
            {error}
          </div>
        )}

        {loading && (
          <div className="mt-6 grid gap-4 lg:grid-cols-2 xl:grid-cols-3">
            {[1, 2, 3].map((item) => (
              <div
                key={item}
                className="h-48 animate-pulse rounded-xl border border-white/[0.06] bg-[#0c1220]"
              />
            ))}
          </div>
        )}

        {!loading && !error && projects.length === 0 && (
          <div className="ev-panel mt-8 px-6 py-16 text-center">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-violet-400/20 bg-violet-500/10 text-lg font-semibold text-violet-300">
              E
            </div>

            <h2 className="mt-5 text-lg font-semibold">No projects yet</h2>

            <p className="mx-auto mt-2 max-w-md text-sm leading-6 text-slate-500">
              Create your first EvoMind research project and begin with a
              versioned tabular dataset.
            </p>

            <Link
              href="/projects/new"
              className="ev-primary-button mt-6 px-5 py-2.5 text-sm font-medium"
            >
              Create project
            </Link>
          </div>
        )}

        {!loading && !error && projects.length > 0 && (
          <div className="mt-6 grid gap-4 lg:grid-cols-2 xl:grid-cols-3">
            {projects.map((project) => (
              <Link
                key={project.id}
                href={`/projects/${project.id}`}
                className="group ev-panel p-5 transition hover:-translate-y-0.5 hover:border-violet-400/25"
              >
                <div className="flex items-start justify-between gap-4">
                  <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-violet-400/15 bg-violet-500/8 text-sm font-semibold text-violet-300">
                    {project.name.slice(0, 1).toUpperCase()}
                  </div>

                  <StatusBadge status={project.status} />
                </div>

                <h2 className="mt-5 text-lg font-semibold transition group-hover:text-violet-200">
                  {project.name}
                </h2>

                <p className="mt-2 min-h-12 text-sm leading-6 text-slate-500">
                  {project.description ?? "No description provided."}
                </p>

                <div className="mt-6 flex items-center justify-between border-t border-white/[0.06] pt-4">
                  <span className="text-xs text-slate-600">
                    Created {new Date(project.created_at).toLocaleDateString()}
                  </span>

                  <span className="text-xs text-violet-300">
                    Open project →
                  </span>
                </div>
              </Link>
            ))}
          </div>
        )}
      </section>
    </main>
  );
}
