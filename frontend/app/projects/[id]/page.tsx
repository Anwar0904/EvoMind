"use client";

import Link from "next/link";
import { FormEvent, useCallback, useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import PrimaryButton from "@/components/primary-button";
import StatusBadge from "@/components/status-badge";
import WorkflowHeader from "@/components/workflow-header";
import { API_BASE_URL, Project } from "@/lib/api";

export default function ProjectDetailPage() {
  const params = useParams<{
    id: string;
  }>();

  const router = useRouter();

  const [project, setProject] = useState<Project | null>(null);

  const [name, setName] = useState("");

  const [description, setDescription] = useState("");

  const [loading, setLoading] = useState(true);

  const [saving, setSaving] = useState(false);

  const [deleting, setDeleting] = useState(false);

  const [saved, setSaved] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const loadProject = useCallback(async () => {
    try {
      const response = await fetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}`,
        {
          credentials: "include",
        },
      );

      if (response.status === 401) {
        router.replace("/login");
        return;
      }

      if (response.status === 404) {
        setError("Project not found.");
        return;
      }

      if (!response.ok) {
        setError("Unable to load project.");
        return;
      }

      const data: Project = await response.json();

      setProject(data);
      setName(data.name);
      setDescription(data.description ?? "");
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setLoading(false);
    }
  }, [params.id, router]);

  useEffect(() => {
    // Initial synchronization with persisted project state.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadProject();
  }, [loadProject]);

  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    setSaving(true);
    setSaved(false);
    setError(null);

    try {
      const response = await fetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}`,
        {
          method: "PATCH",
          credentials: "include",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            name,
            description: description.trim() || null,
          }),
        },
      );

      if (response.status === 401) {
        router.replace("/login");
        return;
      }

      if (response.status === 404) {
        setError("Project not found.");
        return;
      }

      if (!response.ok) {
        const data = await response.json();

        setError(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to update project.",
        );

        return;
      }

      const data: Project = await response.json();

      setProject(data);
      setName(data.name);
      setDescription(data.description ?? "");

      setSaved(true);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete() {
    const confirmed = window.confirm(
      "Delete this project? This action cannot be undone.",
    );

    if (!confirmed) {
      return;
    }

    setDeleting(true);
    setError(null);

    try {
      const response = await fetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}`,
        {
          method: "DELETE",
          credentials: "include",
        },
      );

      if (response.status === 401) {
        router.replace("/login");
        return;
      }

      if (response.status === 204) {
        router.push("/projects");
        return;
      }

      const data = await response.json().catch(() => null);

      setError(
        typeof data?.detail === "string"
          ? data.detail
          : "Unable to delete project.",
      );
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setDeleting(false);
    }
  }

  if (loading) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader currentStep={1} backHref="/projects" />

        <section className="mx-auto w-full max-w-5xl px-6 py-12">
          <div className="animate-pulse">
            <div className="h-3 w-24 rounded bg-violet-400/10" />

            <div className="mt-4 h-10 w-72 rounded bg-white/[0.05]" />

            <div className="mt-3 h-4 w-96 max-w-full rounded bg-white/[0.035]" />

            <div className="mt-10 h-[420px] rounded-xl border border-white/[0.06] bg-[#0b1120]" />
          </div>
        </section>
      </main>
    );
  }

  if (!project) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader currentStep={1} backHref="/projects" />

        <section className="mx-auto w-full max-w-5xl px-6 py-12">
          <div className="rounded-xl border border-rose-400/20 bg-rose-400/[0.06] p-5 text-sm text-rose-300">
            {error ?? "Project not found."}
          </div>
        </section>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      <WorkflowHeader currentStep={1} backHref="/projects" />

      <section className="mx-auto w-full max-w-5xl px-6 py-10 sm:py-12">
        <div className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
              Project workspace
            </p>

            <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
              {project.name}
            </h1>

            <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
              Manage the research workspace before moving into dataset analysis
              and experiment configuration.
            </p>
          </div>

          <StatusBadge status={project.status} />
        </div>

        {error && (
          <div className="mt-6 rounded-lg border border-rose-400/20 bg-rose-400/[0.06] px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}

        {saved && (
          <div className="mt-6 flex items-center gap-2 rounded-lg border border-emerald-400/20 bg-emerald-400/[0.06] px-4 py-3 text-sm text-emerald-300">
            <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-400/10 text-[10px]">
              ✓
            </span>
            Project changes saved.
          </div>
        )}

        <nav aria-label="Project navigation" className="mt-8 flex flex-wrap gap-5 text-sm text-violet-300">
          <Link href={`/projects/${params.id}/datasets`}>Datasets</Link>
          <Link href={`/projects/${params.id}/evolution`}>Evolution</Link>
          <Link href={`/projects/${params.id}/models`}>Model Registry</Link>
        </nav>

        <div className="mt-8 grid gap-6 lg:grid-cols-[1.25fr_0.75fr]">
          <form onSubmit={handleSave} className="ev-panel p-6 sm:p-8">
            <div className="border-b border-white/[0.06] pb-5">
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                Project details
              </p>

              <h2 className="mt-2 text-lg font-semibold text-white">
                Research Context
              </h2>

              <p className="mt-1 text-sm leading-6 text-slate-500">
                Keep the project identity clear and focused on the
                machine-learning problem.
              </p>
            </div>

            <div className="mt-6">
              <label
                htmlFor="name"
                className="text-sm font-medium text-slate-200"
              >
                Project Name
              </label>

              <input
                id="name"
                value={name}
                onChange={(event) => {
                  setName(event.target.value);
                  setSaved(false);
                }}
                maxLength={200}
                required
                className="ev-input mt-2 px-4 py-3"
              />
            </div>

            <div className="mt-6">
              <label
                htmlFor="description"
                className="text-sm font-medium text-slate-200"
              >
                Problem Description
              </label>

              <textarea
                id="description"
                value={description}
                onChange={(event) => {
                  setDescription(event.target.value);
                  setSaved(false);
                }}
                maxLength={2000}
                rows={6}
                className="ev-input mt-2 resize-none px-4 py-3 leading-6"
                placeholder="Describe the research problem..."
              />
            </div>

            <div className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.06] pt-6">
              <button
                type="button"
                onClick={handleDelete}
                disabled={deleting}
                className="inline-flex min-h-11 items-center justify-center rounded-lg border border-rose-400/20 bg-rose-400/[0.04] px-4 py-2.5 text-sm text-rose-300 transition hover:border-rose-400/35 hover:bg-rose-400/[0.08] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {deleting ? "Deleting..." : "Delete Project"}
              </button>

              <PrimaryButton
                type="submit"
                disabled={saving}
                className="min-w-[150px]"
              >
                {saving ? "Saving..." : "Save Changes"}
              </PrimaryButton>
            </div>
          </form>

          <aside className="space-y-4">
            <section className="ev-panel p-5">
              <p className="text-[10px] font-medium uppercase tracking-[0.16em] text-violet-400">
                Next step
              </p>

              <h2 className="mt-2 text-lg font-semibold">Dataset</h2>

              <p className="mt-2 text-sm leading-6 text-slate-500">
                Upload or select the versioned CSV dataset that will support
                this project.
              </p>

              <Link
                href={`/projects/${params.id}/datasets`}
                className="ev-primary-button mt-5 w-full px-5 py-2.5 text-sm font-medium"
              >
                Continue to Dataset
                <span>→</span>
              </Link>
            </section>

            <section className="ev-panel p-5">
              <h2 className="text-lg font-semibold">Evolution</h2>
              <p className="mt-2 text-sm leading-6 text-slate-400">Explore bounded pipeline searches and their best validation pipelines.</p>
              <Link href={`/projects/${params.id}/evolution`} className="mt-4 inline-block text-sm text-violet-300 hover:text-white">View Evolution →</Link>
            </section>

            <section className="ev-panel overflow-hidden">
              <div className="border-b border-white/[0.06] px-5 py-4">
                <p className="text-xs font-medium text-slate-300">Workflow</p>
              </div>

              <div className="p-5">
                <div className="space-y-5">
                  <WorkflowItem
                    number="01"
                    title="Project"
                    detail="Workspace created"
                    state="complete"
                  />

                  <WorkflowItem
                    number="02"
                    title="Dataset"
                    detail="Upload and version data"
                    state="next"
                  />

                  <WorkflowItem
                    number="03"
                    title="Configure"
                    detail="Define ML execution"
                    state="pending"
                  />

                  <WorkflowItem
                    number="04"
                    title="Run"
                    detail="Execute experiments"
                    state="pending"
                  />
                </div>
              </div>
            </section>

            <section className="rounded-xl border border-blue-400/10 bg-blue-400/[0.025] p-5">
              <div className="flex gap-3">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-blue-400/10 text-xs font-semibold text-blue-300">
                  i
                </div>

                <div>
                  <p className="text-xs font-medium text-slate-300">
                    Research integrity
                  </p>

                  <p className="mt-1 text-xs leading-5 text-slate-600">
                    Task type, target column, evaluation strategy and metrics
                    are configured explicitly later instead of being guessed
                    here.
                  </p>
                </div>
              </div>
            </section>
          </aside>
        </div>

        <div className="mt-8 flex items-center justify-between border-t border-white/[0.06] pt-5">
          <div className="text-[11px] text-slate-700">Project ID</div>

          <div className="font-mono text-[10px] text-slate-600">
            {project.id}
          </div>
        </div>
      </section>
    </main>
  );
}

function WorkflowItem({
  number,
  title,
  detail,
  state,
}: {
  number: string;
  title: string;
  detail: string;
  state: "complete" | "next" | "pending";
}) {
  const indicator =
    state === "complete"
      ? "border-emerald-400/25 bg-emerald-400/10 text-emerald-300"
      : state === "next"
        ? "border-violet-400/30 bg-violet-500/10 text-violet-300"
        : "border-white/[0.07] bg-white/[0.02] text-slate-700";

  const titleStyle = state === "pending" ? "text-slate-600" : "text-slate-300";

  return (
    <div className="flex gap-3">
      <div
        className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full border text-[9px] font-semibold ${indicator}`}
      >
        {state === "complete" ? "✓" : number}
      </div>

      <div className="min-w-0">
        <p className={`text-xs font-medium ${titleStyle}`}>{title}</p>

        <p className="mt-0.5 text-[11px] text-slate-700">{detail}</p>
      </div>
    </div>
  );
}
