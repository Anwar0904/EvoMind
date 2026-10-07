"use client";

import { apiFetch } from "@/lib/http";

import Link from "@/components/app-link";
import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import ProjectDashboard from "@/components/project-dashboard";
import StatusBadge from "@/components/status-badge";
import WorkflowHeader from "@/components/workflow-header";
import { API_BASE_URL, Project } from "@/lib/api";
import {
  fieldClass,
  getErrorMessage,
  pageBackgroundStyle,
  panelClass,
  primaryButtonClass,
  secondaryButtonClass,
} from "@/lib/ui";

const NAME_MAX = 200;
const DESCRIPTION_MAX = 2000;

/* ------------------------------------------------------------------ */
/* Small pieces                                                        */
/* ------------------------------------------------------------------ */

function Spinner() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      className="h-4 w-4 animate-spin"
      aria-hidden="true"
    >
      <circle
        cx="12"
        cy="12"
        r="9"
        stroke="currentColor"
        strokeOpacity="0.3"
        strokeWidth="3"
      />
      <path
        d="M21 12a9 9 0 0 0-9-9"
        stroke="currentColor"
        strokeWidth="3"
        strokeLinecap="round"
      />
    </svg>
  );
}

function formatCreated(iso: string): string | null {
  const date = new Date(iso);

  if (Number.isNaN(date.getTime())) {
    return null;
  }

  return date.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

const quickLinks = [
  {
    label: "Datasets",
    path: "datasets",
    icon: (
      <>
        <ellipse cx="12" cy="5" rx="7" ry="3" />
        <path d="M5 5v7c0 1.7 3.1 3 7 3s7-1.3 7-3V5" />
        <path d="M5 12v7c0 1.7 3.1 3 7 3s7-1.3 7-3v-7" />
      </>
    ),
  },
  {
    label: "Evolution",
    path: "evolution",
    icon: (
      <>
        <path d="M8 3c0 5 8 5 8 9s-8 4-8 9" />
        <path d="M16 3c0 5-8 5-8 9s8 4 8 9" />
        <path d="M9.2 6.5h5.6M8.6 12h6.8M9.2 17.5h5.6" />
      </>
    ),
  },
  {
    label: "Model Registry",
    path: "models",
    icon: (
      <>
        <path d="M8 4h8v4a4 4 0 0 1-8 0V4Z" />
        <path d="M9 20h6M12 12v8M8 6H4v1a5 5 0 0 0 5 5M16 6h4v1a5 5 0 0 1-5 5" />
      </>
    ),
  },
];

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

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

  const [confirmingDelete, setConfirmingDelete] = useState(false);

  const [saved, setSaved] = useState(false);

  const [copied, setCopied] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const cancelDeleteRef = useRef<HTMLButtonElement | null>(null);

  const loadProject = useCallback(async () => {
    try {
      const response = await apiFetch(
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
      setError(null);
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

  const dirty =
    project !== null &&
    (name !== project.name || description !== (project.description ?? ""));

  // Warn before leaving the tab with unsaved edits.
  useEffect(() => {
    if (!dirty) {
      return;
    }

    function onBeforeUnload(event: BeforeUnloadEvent) {
      event.preventDefault();
    }

    window.addEventListener("beforeunload", onBeforeUnload);

    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [dirty]);

  // Escape closes the delete dialog (unless a delete is in flight).
  useEffect(() => {
    if (!confirmingDelete) {
      return;
    }

    cancelDeleteRef.current?.focus();

    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape" && !deleting) {
        setConfirmingDelete(false);
      }
    }

    window.addEventListener("keydown", onKeyDown);

    return () => window.removeEventListener("keydown", onKeyDown);
  }, [confirmingDelete, deleting]);

  function retryLoad() {
    setLoading(true);
    setError(null);
    void loadProject();
  }

  function discardChanges() {
    if (!project) {
      return;
    }

    setName(project.name);
    setDescription(project.description ?? "");
    setSaved(false);
    setError(null);
  }

  async function copyProjectId() {
    if (!project) {
      return;
    }

    try {
      await navigator.clipboard.writeText(project.id);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard access can be blocked; the ID stays selectable on screen.
    }
  }

  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (saving) {
      return;
    }

    const trimmedName = name.trim();

    if (!trimmedName) {
      setError("Please give your project a name.");
      return;
    }

    setSaving(true);
    setSaved(false);
    setError(null);

    try {
      const response = await apiFetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}`,
        {
          method: "PATCH",
          credentials: "include",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            name: trimmedName,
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
        let detail: unknown;

        try {
          const data = await response.json();
          detail = data?.detail;
        } catch {
          // Body was not JSON; use the generic message.
        }

        setError(getErrorMessage(detail, "Unable to update project."));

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
    setDeleting(true);
    setError(null);

    try {
      const response = await apiFetch(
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

      setConfirmingDelete(false);

      setError(getErrorMessage(data?.detail, "Unable to delete project."));
    } catch {
      setConfirmingDelete(false);
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setDeleting(false);
    }
  }

  /* ---------------------------- Loading ---------------------------- */

  if (loading) {
    return (
      <main
        className="min-h-screen bg-[#05070f] text-white"
        style={pageBackgroundStyle}
      >
        <WorkflowHeader currentStep={1} backHref="/projects" />

        <section className="mx-auto w-full max-w-5xl px-6 py-12">
          <div className="animate-pulse" aria-label="Loading project">
            <div className="flex items-center gap-4">
              <div className="h-14 w-14 rounded-2xl bg-white/[0.06]" />

              <div>
                <div className="h-8 w-72 max-w-full rounded bg-white/[0.07]" />
                <div className="mt-3 h-4 w-96 max-w-full rounded bg-white/[0.04]" />
              </div>
            </div>

            <div className="mt-8 flex gap-3">
              <div className="h-10 w-28 rounded-xl bg-white/[0.05]" />
              <div className="h-10 w-28 rounded-xl bg-white/[0.05]" />
              <div className="h-10 w-36 rounded-xl bg-white/[0.05]" />
            </div>

            <div className="mt-8 h-[360px] rounded-2xl border border-white/[0.06] bg-[#0b1020]" />
          </div>
        </section>
      </main>
    );
  }

  /* ----------------------------- Error ----------------------------- */

  if (!project) {
    return (
      <main
        className="min-h-screen bg-[#05070f] text-white"
        style={pageBackgroundStyle}
      >
        <WorkflowHeader currentStep={1} backHref="/projects" />

        <section className="mx-auto w-full max-w-5xl px-6 py-12">
          <div
            role="alert"
            className="mx-auto max-w-lg rounded-2xl border border-rose-400/20 bg-rose-400/[0.06] p-8 text-center"
          >
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-rose-400/25 bg-rose-400/10 text-rose-300">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-5 w-5"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="9" />
                <path d="M12 8v5M12 16.5v.01" />
              </svg>
            </div>

            <h1 className="mt-4 text-lg font-semibold text-rose-100">
              {error ?? "Project not found."}
            </h1>

            <p className="mt-1 text-sm text-rose-300/70">
              The project may have been removed, or the connection dropped.
            </p>

            <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
              <button
                type="button"
                onClick={retryLoad}
                className={`${secondaryButtonClass} h-10 px-4 text-sm`}
              >
                Try again
              </button>

              <Link
                href="/projects"
                className={`${primaryButtonClass} h-10 px-4 text-sm`}
              >
                Back to projects
              </Link>
            </div>
          </div>
        </section>
      </main>
    );
  }

  const created = formatCreated(project.created_at);

  /* ----------------------------- Main ------------------------------ */

  return (
    <main
      className="min-h-screen bg-[#05070f] text-white"
      style={pageBackgroundStyle}
    >
      <WorkflowHeader currentStep={1} backHref="/projects" />

      <section className="mx-auto w-full max-w-5xl px-6 py-10 sm:py-12">
        {/* Hero */}
        <div className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex items-start gap-4">
            <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl border border-violet-400/30 bg-linear-to-br from-violet-500/30 to-blue-500/20 text-xl font-semibold text-violet-100 shadow-[0_0_30px_rgba(124,92,255,0.3)]">
              {project.name.slice(0, 1).toUpperCase()}
            </div>

            <div className="min-w-0">
              <h1 className="break-words text-3xl font-bold tracking-tight sm:text-4xl">
                {project.name}
              </h1>

              {created && (
                <p className="mt-1 text-xs text-slate-500">Created {created}</p>
              )}

              {project.description && (
                <p className="mt-3 max-w-2xl text-[15px] leading-6 text-slate-300">
                  {project.description}
                </p>
              )}

              <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
                Monitor datasets, experiments, evolutionary search, and verified
                model evidence from one project view.
              </p>
            </div>
          </div>

          <div className="shrink-0">
            <StatusBadge status={project.status} />
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-6 flex items-start gap-3 rounded-xl border border-rose-400/20 bg-rose-400/[0.06] px-4 py-3 text-sm text-rose-300"
          >
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="mt-0.5 h-4 w-4 shrink-0"
              aria-hidden="true"
            >
              <circle cx="12" cy="12" r="9" />
              <path d="M12 8v5M12 16.5v.01" />
            </svg>
            <span>{error}</span>
          </div>
        )}

        {saved && (
          <div
            role="status"
            className="mt-6 flex items-center gap-2 rounded-xl border border-emerald-400/20 bg-emerald-400/[0.06] px-4 py-3 text-sm text-emerald-300"
          >
            <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-400/10 text-[10px]">
              ✓
            </span>
            Project changes saved.
          </div>
        )}

        {/* Quick navigation */}
        <nav
          aria-label="Project navigation"
          className="mt-8 flex flex-wrap gap-3"
        >
          {quickLinks.map((link) => (
            <Link
              key={link.path}
              href={`/projects/${params.id}/${link.path}`}
              className="group inline-flex h-11 items-center gap-2.5 rounded-xl border border-white/10 bg-white/[0.03] px-4 text-sm font-medium text-slate-200 transition hover:-translate-y-0.5 hover:border-violet-400/35 hover:bg-violet-500/10 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400/60"
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-4 w-4 text-violet-300"
                aria-hidden="true"
              >
                {link.icon}
              </svg>
              {link.label}
            </Link>
          ))}
        </nav>

        <ProjectDashboard key={params.id} projectId={params.id} />

        {/* Settings */}
        <section className="mt-12" aria-label="Project settings">
          <p className="text-xs font-medium uppercase tracking-widest text-slate-400">
            Project Settings
          </p>

          <h2 className="mt-2 text-xl font-semibold">
            Workspace Configuration
          </h2>

          <div className="mt-6 grid gap-6 lg:grid-cols-[1.25fr_0.75fr]">
            <form
              onSubmit={handleSave}
              className={`${panelClass} p-6 shadow-[0_0_80px_-40px_rgba(124,92,255,0.5)] sm:p-8`}
            >
              <div className="border-b border-white/[0.06] pb-5">
                <h2 className="text-lg font-semibold text-white">
                  Research Context
                </h2>

                <p className="mt-1 text-sm leading-6 text-slate-400">
                  Keep the project identity clear and focused on the
                  machine-learning problem.
                </p>
              </div>

              <div className="mt-6">
                <div className="flex items-baseline justify-between">
                  <label
                    htmlFor="name"
                    className="text-[15px] font-medium text-slate-100"
                  >
                    Project Name
                  </label>

                  <span className="text-[11px] tabular-nums text-slate-500">
                    {name.length}/{NAME_MAX}
                  </span>
                </div>

                <input
                  id="name"
                  value={name}
                  onChange={(event) => {
                    setName(event.target.value);
                    setSaved(false);
                  }}
                  maxLength={NAME_MAX}
                  required
                  autoComplete="off"
                  className={`${fieldClass} mt-2 h-12`}
                />
              </div>

              <div className="mt-6">
                <div className="flex items-baseline justify-between">
                  <label
                    htmlFor="description"
                    className="text-[15px] font-medium text-slate-100"
                  >
                    Problem Description
                  </label>

                  <span className="text-[11px] tabular-nums text-slate-500">
                    {description.length}/{DESCRIPTION_MAX}
                  </span>
                </div>

                <textarea
                  id="description"
                  value={description}
                  onChange={(event) => {
                    setDescription(event.target.value);
                    setSaved(false);
                  }}
                  maxLength={DESCRIPTION_MAX}
                  rows={6}
                  className={`${fieldClass} mt-2 resize-none py-3 leading-6`}
                  placeholder="Describe the research problem..."
                />
              </div>

              <div className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.06] pt-6">
                <p className="flex items-center gap-2 text-xs text-slate-500">
                  <span
                    aria-hidden="true"
                    className={`h-1.5 w-1.5 rounded-full ${
                      dirty ? "bg-amber-400" : "bg-emerald-400/70"
                    }`}
                  />
                  {dirty
                    ? "You have unsaved changes"
                    : "Everything is up to date"}
                </p>

                <div className="flex items-center gap-3">
                  {dirty && (
                    <button
                      type="button"
                      onClick={discardChanges}
                      disabled={saving}
                      className={`${secondaryButtonClass} h-11 px-4 text-sm`}
                    >
                      Discard
                    </button>
                  )}

                  <button
                    type="submit"
                    disabled={saving || !dirty || !name.trim()}
                    className={`${primaryButtonClass} h-11 min-w-[150px] px-5 text-sm`}
                  >
                    {saving ? (
                      <>
                        <Spinner />
                        Saving...
                      </>
                    ) : (
                      "Save Changes"
                    )}
                  </button>
                </div>
              </div>
            </form>

            <aside className="space-y-4">
              <section className={`${panelClass} relative overflow-hidden p-5`}>
                <div className="pointer-events-none absolute -right-10 -top-10 h-32 w-32 rounded-full bg-violet-600/20 blur-3xl" />

                <div className="relative">
                  <p className="text-[10px] font-medium uppercase tracking-[0.16em] text-violet-400">
                    Next step
                  </p>

                  <h2 className="mt-2 text-lg font-semibold">Dataset</h2>

                  <p className="mt-2 text-sm leading-6 text-slate-400">
                    Upload or select the versioned CSV dataset that will support
                    this project.
                  </p>

                  <Link
                    href={`/projects/${params.id}/datasets`}
                    className={`${primaryButtonClass} mt-5 h-11 w-full px-5 text-sm`}
                  >
                    Continue to Dataset
                    <span aria-hidden="true">→</span>
                  </Link>
                </div>
              </section>

              <section className={`${panelClass} p-5`}>
                <h2 className="text-lg font-semibold">Evolution</h2>

                <p className="mt-2 text-sm leading-6 text-slate-400">
                  Explore bounded pipeline searches and their best validation
                  pipelines.
                </p>

                <Link
                  href={`/projects/${params.id}/evolution`}
                  className="mt-4 inline-block text-sm font-medium text-violet-300 transition hover:text-white"
                >
                  View Evolution →
                </Link>
              </section>

              <section className="rounded-2xl border border-blue-400/15 bg-blue-400/[0.035] p-5">
                <div className="flex gap-3">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-blue-400/10 text-xs font-semibold text-blue-300">
                    i
                  </div>

                  <div>
                    <p className="text-sm font-medium text-slate-200">
                      Research integrity
                    </p>

                    <p className="mt-1 text-xs leading-5 text-slate-400">
                      Task type, target column, evaluation strategy and metrics
                      are configured explicitly later instead of being guessed
                      here.
                    </p>
                  </div>
                </div>
              </section>
            </aside>
          </div>
        </section>

        {/* Danger zone */}
        <section
          aria-label="Danger zone"
          className="mt-10 flex flex-col gap-4 rounded-2xl border border-rose-400/15 bg-rose-400/[0.03] p-5 sm:flex-row sm:items-center sm:justify-between sm:p-6"
        >
          <div>
            <h2 className="text-sm font-semibold text-rose-200">
              Delete this project
            </h2>

            <p className="mt-1 text-sm text-slate-400">
              Permanently remove this project. This action cannot be undone.
            </p>
          </div>

          <button
            type="button"
            onClick={() => setConfirmingDelete(true)}
            disabled={deleting}
            className="inline-flex h-11 shrink-0 items-center justify-center rounded-xl border border-rose-400/25 bg-rose-400/[0.06] px-4 text-sm font-medium text-rose-300 transition hover:border-rose-400/40 hover:bg-rose-400/[0.12] disabled:cursor-not-allowed disabled:opacity-50"
          >
            Delete Project
          </button>
        </section>

        {/* Project ID */}
        <div className="mt-8 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-5">
          <div className="text-[11px] text-slate-500">Project ID</div>

          <div className="flex items-center gap-3">
            <span className="break-all font-mono text-[11px] text-slate-400">
              {project.id}
            </span>

            <button
              type="button"
              onClick={copyProjectId}
              className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[11px] text-slate-300 transition hover:bg-white/[0.08] hover:text-white"
            >
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
        </div>
      </section>

      {/* Delete confirmation */}
      {confirmingDelete && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 px-4 backdrop-blur-sm"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget && !deleting) {
              setConfirmingDelete(false);
            }
          }}
        >
          <div
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="delete-title"
            aria-describedby="delete-description"
            className="w-full max-w-md rounded-2xl border border-white/10 bg-[#0b1020] p-6 shadow-[0_30px_90px_-20px_rgba(0,0,0,0.8)]"
          >
            <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-rose-400/25 bg-rose-400/10 text-rose-300">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-5 w-5"
                aria-hidden="true"
              >
                <path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3" />
              </svg>
            </div>

            <h2 id="delete-title" className="mt-4 text-lg font-semibold">
              Delete this project?
            </h2>

            <p
              id="delete-description"
              className="mt-2 text-sm leading-6 text-slate-400"
            >
              <span className="font-medium text-slate-200">{project.name}</span>{" "}
              will be permanently deleted. This action cannot be undone.
            </p>

            <div className="mt-6 flex justify-end gap-3">
              <button
                ref={cancelDeleteRef}
                type="button"
                onClick={() => setConfirmingDelete(false)}
                disabled={deleting}
                className={`${secondaryButtonClass} h-10 px-4 text-sm`}
              >
                Cancel
              </button>

              <button
                type="button"
                onClick={handleDelete}
                disabled={deleting}
                className="inline-flex h-10 items-center justify-center gap-2 rounded-xl border border-rose-400/40 bg-rose-500/90 px-4 text-sm font-semibold text-white transition hover:bg-rose-500 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {deleting ? (
                  <>
                    <Spinner />
                    Deleting...
                  </>
                ) : (
                  "Delete Project"
                )}
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
