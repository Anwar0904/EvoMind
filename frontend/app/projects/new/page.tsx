"use client";

import { apiFetch } from "@/lib/http";

import Link from "@/components/app-link";
import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";

import { API_BASE_URL } from "@/lib/api";

const NAME_MAX = 200;
const DESCRIPTION_MAX = 2000;

const STEPS = ["Project", "Dataset", "Config", "Run"];
const CURRENT_STEP = 1;

const fieldBase =
  "w-full rounded-xl border border-blue-400/30 bg-[#0c1328] px-4 text-[15px] text-white placeholder:text-slate-500 transition focus:border-violet-400/70 focus:outline-none focus:ring-4 focus:ring-violet-500/15";

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

function getErrorMessage(detail: unknown): string {
  if (typeof detail === "string" && detail.trim()) return detail;

  // FastAPI validation errors arrive as an array of { msg } objects.
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        const msg = (item as { msg?: unknown } | null)?.msg;
        return typeof msg === "string" ? msg : null;
      })
      .filter((msg): msg is string => Boolean(msg));

    if (messages.length > 0) return messages.join(" ");
  }

  return "Unable to create project.";
}

/* ------------------------------------------------------------------ */
/* Small pieces                                                        */
/* ------------------------------------------------------------------ */

function ChevronDown() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="pointer-events-none absolute right-4 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400"
      aria-hidden="true"
    >
      <path d="m6 9 6 6 6-6" />
    </svg>
  );
}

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

function WorkflowSteps() {
  return (
    <nav aria-label="Project setup progress">
      <ol className="flex items-center gap-2 text-[13px] sm:gap-3">
        {STEPS.map((label, index) => {
          const number = index + 1;
          const active = number === CURRENT_STEP;
          const done = number < CURRENT_STEP;

          return (
            <li key={label} className="flex items-center gap-2 sm:gap-3">
              <div
                className="flex items-center gap-2"
                aria-current={active ? "step" : undefined}
              >
                <span
                  className={`flex h-7 w-7 items-center justify-center rounded-full text-xs font-semibold ${
                    active
                      ? "bg-violet-200 text-[#1b1448] shadow-[0_0_18px_rgba(196,181,253,0.45)]"
                      : done
                        ? "bg-violet-500/30 text-violet-100"
                        : "border border-white/10 bg-slate-800/70 text-slate-300"
                  }`}
                >
                  {number}
                </span>

                <span
                  className={`${active ? "inline" : "hidden sm:inline"} ${
                    active ? "font-medium text-white" : "text-slate-400"
                  }`}
                >
                  {label}
                </span>
              </div>

              {number < STEPS.length && (
                <span
                  aria-hidden="true"
                  className="h-px w-3 bg-white/15 sm:w-6"
                />
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

type FixedSelectProps = {
  id: string;
  label: string;
  value: string;
  hint?: string;
  tooltip?: string;
};

// Presented like a dropdown (as in the design) but intentionally not editable:
// the backend does not accept these values at project creation.
function FixedSelect({ id, label, value, hint, tooltip }: FixedSelectProps) {
  return (
    <div>
      <label htmlFor={id} className="text-[15px] font-medium text-slate-100">
        {label}
      </label>

      <div className="relative mt-2" title={tooltip}>
        <select
          id={id}
          disabled
          aria-describedby={hint ? `${id}-hint` : undefined}
          className={`${fieldBase} h-12 cursor-not-allowed appearance-none border-blue-400/20 pr-10 text-slate-200 disabled:opacity-100`}
        >
          <option>{value}</option>
        </select>

        <ChevronDown />
      </div>

      {hint && (
        <p
          id={`${id}-hint`}
          className="mt-1.5 text-[11px] leading-4 text-slate-500"
        >
          {hint}
        </p>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export default function NewProjectPage() {
  const router = useRouter();

  const [name, setName] = useState("");
  const [description, setDescription] = useState("");

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const canSubmit = name.trim().length > 0 && !loading;

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (loading) return;

    const trimmedName = name.trim();

    if (!trimmedName) {
      setError("Please give your project a name.");
      return;
    }

    setLoading(true);
    setError(null);

    // Keep the button locked while the next page loads.
    let navigating = false;

    try {
      const response = await apiFetch(`${API_BASE_URL}/api/v1/projects`, {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: trimmedName,
          description: description.trim() || null,
        }),
      });

      if (response.status === 401) {
        navigating = true;
        router.replace("/login");
        return;
      }

      if (!response.ok) {
        let detail: unknown;

        try {
          const data = await response.json();
          detail = data?.detail;
        } catch {
          // Response body was not JSON; fall back to the generic message.
        }

        setError(getErrorMessage(detail));

        return;
      }

      const project = await response.json();

      navigating = true;
      router.push(`/projects/${project.id}/datasets`);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      if (!navigating) {
        setLoading(false);
      }
    }
  }

  return (
    <main
      className="relative min-h-screen overflow-hidden bg-[#05070f] text-white"
      style={{
        backgroundImage:
          "radial-gradient(ellipse 55% 45% at 85% 100%, rgba(91,50,200,0.28), transparent 70%), radial-gradient(ellipse 50% 40% at 5% 0%, rgba(40,50,140,0.22), transparent 70%)",
      }}
    >
      <div className="relative z-10 flex min-h-screen items-center justify-center px-4 py-8 sm:px-8">
        <div className="w-full max-w-[680px] rounded-3xl border border-white/[0.09] bg-[#080d1c]/95 shadow-[0_30px_90px_-30px_rgba(91,50,200,0.55)]">
          <div className="p-6 sm:p-8">
            {/* Top bar: back + steps */}
            <div className="flex items-center justify-between gap-4">
              <Link
                href="/projects"
                className="inline-flex items-center gap-2 rounded-lg text-sm text-slate-300 transition hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400/60"
              >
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
                  <path d="M19 12H5M11 6l-6 6 6 6" />
                </svg>
                Back
              </Link>

              <WorkflowSteps />
            </div>

            {/* Title */}
            <div className="mt-8">
              <h1 className="text-3xl font-bold tracking-tight sm:text-[34px]">
                Create New Project
              </h1>

              <p className="mt-1.5 text-[15px] text-slate-400">
                Tell EvoMind about your problem.
              </p>
            </div>

            <form onSubmit={handleSubmit} className="mt-6">
              {/* Name + description */}
              <div className="rounded-2xl bg-white/[0.025] p-3 sm:-mx-3">
                <div>
                  <div className="flex items-baseline justify-between">
                    <label
                      htmlFor="name"
                      className="text-[15px] font-medium text-slate-100"
                    >
                      Project Name
                    </label>

                    {name.length > 0 && (
                      <span className="text-[11px] tabular-nums text-slate-500">
                        {name.length}/{NAME_MAX}
                      </span>
                    )}
                  </div>

                  <input
                    id="name"
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                    required
                    autoFocus
                    autoComplete="off"
                    maxLength={NAME_MAX}
                    placeholder="Customer Churn Optimization"
                    className={`${fieldBase} mt-2 h-12`}
                  />
                </div>

                <div className="mt-5">
                  <div className="flex items-baseline justify-between">
                    <label
                      htmlFor="description"
                      className="text-[15px] font-medium text-slate-100"
                    >
                      Problem Description
                    </label>

                    {description.length > 0 && (
                      <span className="text-[11px] tabular-nums text-slate-500">
                        {description.length}/{DESCRIPTION_MAX}
                      </span>
                    )}
                  </div>

                  <textarea
                    id="description"
                    value={description}
                    onChange={(event) => setDescription(event.target.value)}
                    maxLength={DESCRIPTION_MAX}
                    rows={3}
                    placeholder="Describe the machine-learning problem you want EvoMind to optimize."
                    className={`${fieldBase} mt-2 min-h-[88px] resize-none py-3 leading-6`}
                  />
                </div>
              </div>

              {/* Task type + metric */}
              <div className="mt-6 grid gap-5 sm:grid-cols-2">
                <FixedSelect
                  id="task-type"
                  label="Task Type"
                  value="Determined later"
                  hint="EvoMind will not guess task configuration at project creation."
                  tooltip="Determined later from validated ML configuration"
                />

                <FixedSelect
                  id="target-metric"
                  label="Target Metric"
                  value="Set with experiment plan"
                  hint="Metrics remain explicit and reproducible."
                  tooltip="Configured with experiment plan"
                />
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

              {/* Visibility + actions */}
              <div className="mt-6 grid items-end gap-5 sm:grid-cols-2">
                <FixedSelect
                  id="visibility"
                  label="Project Visibility"
                  value="Private"
                  tooltip="Projects are private to your account"
                />

                <div className="flex items-center gap-3">
                  <Link
                    href="/projects"
                    className="inline-flex h-12 items-center justify-center rounded-xl px-4 text-sm font-medium text-slate-400 transition hover:bg-white/[0.05] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400/60"
                  >
                    Cancel
                  </Link>

                  <button
                    type="submit"
                    disabled={!canSubmit}
                    className="inline-flex h-12 flex-1 items-center justify-center gap-2 rounded-xl border border-white/20 bg-linear-to-r from-violet-500 to-indigo-500 text-base font-semibold text-white shadow-[0_0_36px_rgba(124,92,255,0.45)] transition hover:brightness-110 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-300/70 focus-visible:ring-offset-2 focus-visible:ring-offset-[#080d1c] disabled:cursor-not-allowed disabled:opacity-50 disabled:shadow-none disabled:hover:brightness-100"
                  >
                    {loading ? (
                      <>
                        <Spinner />
                        Creating...
                      </>
                    ) : (
                      "Next →"
                    )}
                  </button>
                </div>
              </div>
            </form>
          </div>
        </div>
      </div>
    </main>
  );
}
