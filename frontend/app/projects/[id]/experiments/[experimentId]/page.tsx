"use client";

import { apiFetch } from "@/lib/http";

import Link from "@/components/app-link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import MetricCard from "@/components/metric-card";
import StatusBadge from "@/components/status-badge";
import WorkflowHeader from "@/components/workflow-header";
import {
  API_BASE_URL,
  Experiment,
  ExperimentResultEnvelope,
} from "@/lib/api";

function RunningVisual() {
  return (
    <div className="relative mx-auto flex h-44 w-44 items-center justify-center">
      <div className="absolute inset-0 rounded-full bg-violet-500/10 blur-3xl" />

      <div className="absolute h-32 w-32 animate-pulse rounded-full border border-violet-400/20" />

      <div className="absolute h-24 w-24 rounded-full border border-blue-400/20" />

      <div className="absolute flex h-16 w-16 items-center justify-center rounded-2xl border border-violet-300/25 bg-gradient-to-br from-violet-500/20 to-blue-500/20">
        <span className="font-mono text-sm text-violet-300">ML</span>
      </div>
    </div>
  );
}

function formatPercent(value: number) {
  return `${(value * 100).toFixed(2)}%`;
}

export default function ExperimentPage() {
  const params = useParams<{
    id: string;
    experimentId: string;
  }>();

  const router = useRouter();

  const [experiment, setExperiment] = useState<Experiment | null>(null);

  const [envelope, setEnvelope] =
    useState<ExperimentResultEnvelope | null>(null);

  const [loading, setLoading] = useState(true);

  const [error, setError] = useState<string | null>(null);

  const loadExperiment = useCallback(async () => {
    try {
      const [experimentResponse, resultResponse] = await Promise.all([
        apiFetch(
          `${API_BASE_URL}/api/v1/projects/${params.id}/experiments/${params.experimentId}`,
          {
            credentials: "include",
          },
        ),
        apiFetch(
          `${API_BASE_URL}/api/v1/projects/${params.id}/experiments/${params.experimentId}/result`,
          {
            credentials: "include",
          },
        ),
      ]);

      if (
        experimentResponse.status === 401 ||
        resultResponse.status === 401
      ) {
        router.replace("/login");
        return;
      }

      if (
        experimentResponse.status === 404 ||
        resultResponse.status === 404
      ) {
        setError("Experiment not found.");
        return;
      }

      if (!experimentResponse.ok || !resultResponse.ok) {
        setError("Unable to load experiment state.");
        return;
      }

      const experimentData: Experiment =
        await experimentResponse.json();

      const resultData: ExperimentResultEnvelope =
        await resultResponse.json();

      setExperiment(experimentData);
      setEnvelope(resultData);
      setError(null);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setLoading(false);
    }
  }, [params.id, params.experimentId, router]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadExperiment();
  }, [loadExperiment]);

  const terminal =
    envelope?.experiment_status === "completed" ||
    envelope?.experiment_status === "failed";

  useEffect(() => {
    if (terminal) {
      return;
    }

    const interval = window.setInterval(() => {
      void loadExperiment();
    }, 2000);

    return () => window.clearInterval(interval);
  }, [terminal, loadExperiment]);

  const metrics = envelope?.result?.validation_metrics ?? null;

  const duration = envelope?.result?.duration_seconds ?? null;

  const status = envelope?.experiment_status ?? experiment?.status ?? "queued";

  const createdAt = useMemo(() => {
    if (!experiment) {
      return null;
    }

    return new Date(experiment.created_at).toLocaleString();
  }, [experiment]);

  if (loading && !experiment) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={4}
          backHref={`/projects/${params.id}`}
        />

        <section className="mx-auto flex min-h-[calc(100vh-64px)] max-w-5xl flex-col items-center justify-center px-6 text-center">
          <RunningVisual />

          <p className="mt-6 text-sm text-slate-500">
            Loading experiment state…
          </p>
        </section>
      </main>
    );
  }

  if (!experiment || !envelope) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={4}
          backHref={`/projects/${params.id}`}
        />

        <section className="mx-auto max-w-4xl px-6 py-16">
          <div className="ev-panel p-8 text-center">
            <h1 className="text-2xl font-semibold">
              Experiment Unavailable
            </h1>

            <p className="mt-3 text-sm text-slate-500">
              {error ?? "Experiment state could not be loaded."}
            </p>
          </div>
        </section>
      </main>
    );
  }

  if (!terminal) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={4}
          backHref={`/projects/${params.id}`}
        />

        <section className="mx-auto flex min-h-[calc(100vh-64px)] max-w-5xl flex-col items-center justify-center px-6 py-16 text-center">
          <RunningVisual />

          <div className="mt-7 flex items-center gap-3">
            <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
              Experiment Execution
            </p>

            <StatusBadge status={status} />
          </div>

          <h1 className="mt-4 text-3xl font-semibold tracking-tight sm:text-4xl">
            {status === "queued"
              ? "Waiting for Worker"
              : "Evaluating Pipeline"}
          </h1>

          <p className="mt-3 max-w-xl text-sm leading-6 text-slate-500">
            {status === "queued"
              ? "The experiment is safely queued and waiting for a background worker."
              : "EvoMind is resolving the immutable dataset configuration, training the pipeline, and evaluating the validation split."}
          </p>

          <div className="mt-8 w-full max-w-md overflow-hidden rounded-full bg-white/[0.05]">
            <div className="h-1.5 w-2/3 animate-pulse rounded-full bg-gradient-to-r from-violet-500 to-blue-500" />
          </div>

          <p className="mt-4 text-[11px] text-slate-700">
            This page polls persisted state. No synthetic progress percentage is
            generated.
          </p>

          <div className="mt-8 grid w-full max-w-3xl gap-3 sm:grid-cols-3">
            <MetricCard
              value={experiment.random_seed}
              label="Random Seed"
            />

            <MetricCard
              value={`${experiment.resource_limits.timeout_seconds}s`}
              label="Timeout"
            />

            <MetricCard
              value={`Gen ${experiment.generation}`}
              label="Generation"
            />
          </div>
        </section>
      </main>
    );
  }

  if (status === "failed") {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={4}
          backHref={`/projects/${params.id}`}
        />

        <section className="mx-auto max-w-5xl px-6 py-12">
          <div className="ev-panel overflow-hidden">
            <div className="border-b border-rose-400/10 bg-rose-400/[0.025] px-6 py-6">
              <div className="flex items-center gap-3">
                <StatusBadge status="failed" />

                <p className="text-xs uppercase tracking-[0.16em] text-rose-300">
                  Experiment failed
                </p>
              </div>

              <h1 className="mt-4 text-3xl font-semibold">
                Pipeline Evaluation Failed
              </h1>
            </div>

            <div className="p-6">
              <p className="text-sm leading-6 text-slate-400">
                {envelope.result?.error?.message ??
                  envelope.job_error ??
                  "The experiment could not complete."}
              </p>

              {envelope.result?.error?.code && (
                <p className="mt-3 font-mono text-xs text-rose-300">
                  {envelope.result.error.code}
                </p>
              )}

              <div className="mt-7 flex flex-wrap gap-3">
                <Link
                  href={`/projects/${params.id}`}
                  className="ev-secondary-button min-h-11 px-5 py-2.5 text-sm"
                >
                  Project
                </Link>
              </div>
            </div>
          </div>
        </section>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      <WorkflowHeader
        currentStep={4}
        backHref={`/projects/${params.id}`}
      />

      <section className="mx-auto w-full max-w-6xl px-6 py-10 sm:py-12">
        <div className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <div className="flex items-center gap-3">
              <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
                Experiment Results
              </p>

              <StatusBadge status="completed" />
            </div>

            <h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">
              Pipeline Evaluation Complete
            </h1>

            <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
              Real validation metrics produced by the persisted EvoMind research
              execution path.
            </p>
          </div>

          <Link
            href={`/projects/${params.id}`}
            className="ev-secondary-button min-h-11 px-5 py-2.5 text-sm"
          >
            Project
          </Link>
        </div>

        <div className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            value={metrics ? formatPercent(metrics.f1_macro) : "—"}
            label="F1 Macro"
            detail="Primary validation metric"
          />

          <MetricCard
            value={metrics ? formatPercent(metrics.accuracy) : "—"}
            label="Accuracy"
            detail="Secondary validation metric"
          />

          <MetricCard
            value={
              duration !== null
                ? `${duration.toFixed(3)}s`
                : "—"
            }
            label="Execution Time"
          />

          <MetricCard
            value={`Gen ${experiment.generation}`}
            label="Generation"
          />
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-[1.1fr_0.9fr]">
          <section className="ev-panel overflow-hidden">
            <div className="border-b border-white/[0.06] px-6 py-5">
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                Validation
              </p>

              <h2 className="mt-2 text-lg font-semibold">
                Evaluation Summary
              </h2>
            </div>

            <div className="grid gap-5 p-6 sm:grid-cols-2">
              <ResultRow
                label="F1 Macro"
                value={metrics ? formatPercent(metrics.f1_macro) : "—"}
              />

              <ResultRow
                label="Accuracy"
                value={metrics ? formatPercent(metrics.accuracy) : "—"}
              />

              <ResultRow
                label="Random Seed"
                value={experiment.random_seed.toString()}
              />

              <ResultRow
                label="Timeout Limit"
                value={`${experiment.resource_limits.timeout_seconds}s`}
              />

              <ResultRow
                label="Memory Limit"
                value={`${experiment.resource_limits.memory_limit_mb} MB`}
              />

              <ResultRow
                label="CPU Threads"
                value={experiment.resource_limits.cpu_threads.toString()}
              />
            </div>
          </section>

          <section className="ev-panel overflow-hidden">
            <div className="border-b border-white/[0.06] px-6 py-5">
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                Provenance
              </p>

              <h2 className="mt-2 text-lg font-semibold">
                Experiment Identity
              </h2>
            </div>

            <div className="divide-y divide-white/[0.055]">
              <IdentityRow
                label="Experiment"
                value={experiment.id}
              />

              <IdentityRow
                label="Run"
                value={experiment.run_id}
              />

              <IdentityRow
                label="Dataset Version"
                value={experiment.dataset_version_id}
              />

              <IdentityRow
                label="Pipeline Version"
                value={experiment.pipeline_version_id}
              />

              <IdentityRow
                label="Evaluation Protocol"
                value={experiment.evaluation_protocol_id}
              />
            </div>
          </section>
        </div>

        <section className="mt-6 rounded-xl border border-emerald-400/15 bg-emerald-400/[0.035] p-5">
          <p className="text-xs font-medium text-emerald-300">
            Execution verified
          </p>

          <p className="mt-2 text-sm leading-6 text-slate-500">
            This result was produced through the background job system and
            persisted research runner. The values above are not UI placeholders.
          </p>

          {createdAt && (
            <p className="mt-3 text-[11px] text-slate-700">
              Experiment created {createdAt}
            </p>
          )}
        </section>
      </section>
    </main>
  );
}

function ResultRow({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.018] p-4">
      <p className="text-[11px] uppercase tracking-[0.12em] text-slate-600">
        {label}
      </p>

      <p className="mt-2 text-lg font-semibold text-slate-200">
        {value}
      </p>
    </div>
  );
}

function IdentityRow({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="px-6 py-4">
      <p className="text-[10px] uppercase tracking-[0.14em] text-slate-600">
        {label}
      </p>

      <p className="mt-1 break-all font-mono text-[11px] leading-5 text-slate-400">
        {value}
      </p>
    </div>
  );
}

