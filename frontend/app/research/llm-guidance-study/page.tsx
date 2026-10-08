"use client";

import ErrorState from "@/components/error-state";

import Link from "@/components/app-link";
import { useEffect, useState } from "react";
import { Fields } from "@/components/evidence-fields";
import { formatMetric } from "@/lib/format";
import MetricCard from "@/components/metric-card";
import {
  fetchLLMGuidanceStudyObservability,
  StudyApiError,
  type LLMGuidanceStudyObservability,
} from "@/lib/api";
import Header from "@/components/header";
import { useSessionUser } from "@/components/auth-boundary";

const unknown = (value: number | null) =>
  value === null ? "Not recorded" : String(value);
const delta = (value: number | null) =>
  value === null
    ? "Not recorded"
    : `${value > 0 ? "+" : ""}${value.toFixed(4)}`;
const baselineLabel = (value: string) =>
  value === "mutation_only" ? "mutation-only" : value;

function Counts({
  label,
  counts,
}: {
  label: string;
  counts: Record<string, number>;
}) {
  return (
    <div className="mt-4">
      <h4 className="mb-3 text-sm font-semibold text-slate-300">{label}</h4>
      {Object.keys(counts).length > 0 ? (
        <Fields values={counts} />
      ) : (
        <p className="text-sm text-slate-400">None recorded.</p>
      )}
    </div>
  );
}

export default function LLMGuidanceStudyPage() {
  const user = useSessionUser();
  const [study, setStudy] = useState<LLMGuidanceStudyObservability | null>(
    null,
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError(null);
      setUnavailable(false);
      try {
        const evidence = await fetchLLMGuidanceStudyObservability(
          controller.signal,
        );
        if (!controller.signal.aborted) setStudy(evidence);
      } catch (cause) {
        if (controller.signal.aborted) return;
        setStudy(null);
        if (cause instanceof StudyApiError && cause.status === 404) {
          setUnavailable(true);
          return;
        }
        setError(
          cause instanceof StudyApiError
            ? "Stored study evidence could not be loaded. Invalid or inconsistent artifacts cannot be displayed."
            : "Unable to connect to the research API.",
        );
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    void load();
    return () => controller.abort();
  }, [retry]);

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      {/* Header */}
      <Header user={user} />

      <div className="mx-auto max-w-6xl space-y-6 px-6 py-10 sm:py-12">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs uppercase tracking-[0.18em] text-violet-400">
              Research evidence
            </p>
            <h1 className="mt-2 text-3xl font-semibold">
              LLM Guidance Development Study
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">
              Recorded provider activity, conservative resource accounting, and
              descriptive comparisons from the development study.
            </p>
          </div>
          <button
            disabled={loading}
            onClick={() => setRetry((value) => value + 1)}
            className="rounded-lg border border-white/10 px-4 py-2 text-sm text-slate-300 hover:border-violet-400/40 disabled:opacity-50"
          >
            Refresh evidence
          </button>
        </div>
        {loading && (
          <p role="status" className="text-sm text-slate-400">
            Loading validated study evidence…
          </p>
        )}
        {unavailable && (
          <section className="ev-panel p-6">
            <h2 className="font-semibold">Study evidence unavailable</h2>
            <p className="mt-2 text-sm leading-6 text-slate-400">
              No initialized LLM guidance study evidence is available. This page
              displays recorded study evidence when available.
            </p>
          </section>
        )}
        {error && <ErrorState>{error}</ErrorState>}
        {study && !loading && (
          <>
            <section className="ev-panel p-6 sm:p-8">
              <h2 className="text-lg font-semibold">Protocol / Runtime</h2>
              <p className="mb-5 mt-2 text-sm leading-6 text-slate-400">
                Runtime recorded at study initialization. This snapshot does not
                establish which model served later requests.
              </p>
              <Fields
                values={{
                  "Study ID": study.study_id,
                  "Schema Version": study.schema_version,
                  Provider: study.runtime.provider ?? "Not recorded",
                  "Requested Model":
                    study.runtime.model_requested ?? "Not recorded",
                  "Observed Model Identity":
                    study.runtime.model_identity_status ?? "Not recorded",
                  "Observed Model Name":
                    study.runtime.model_name ?? "Not recorded",
                  "Model Digest": study.runtime.model_digest ?? "Not recorded",
                  Timeout:
                    study.runtime.timeout_seconds === null
                      ? "Not recorded"
                      : `${study.runtime.timeout_seconds} seconds`,
                  "Schema Enforcement":
                    study.runtime.schema_enforcement ?? "Not recorded",
                }}
              />
            </section>

            <section className="ev-panel p-6 sm:p-8">
              <h2 className="text-lg font-semibold">Resource Accounting</h2>
              <p className="mt-2 text-sm leading-6 text-slate-400">
                Reservations are never refunded. Recorded case usage may omit
                interrupted work; unknown outcome totals remain unknown.
              </p>
              <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                <MetricCard
                  label="Reserved Fits"
                  value={study.resources.reserved_fits}
                />
                <MetricCard
                  label="Actual Recorded Fits"
                  value={unknown(study.resources.actual_fits)}
                />
                <MetricCard
                  label="Recorded Case Fits"
                  value={study.resources.recorded_case_fits}
                />
                <MetricCard
                  label="Reserved Calls"
                  value={study.resources.reserved_calls}
                />
                <MetricCard
                  label="Actual Recorded Calls"
                  value={unknown(study.resources.actual_calls)}
                />
                <MetricCard
                  label="Recorded Case Calls"
                  value={study.resources.recorded_case_calls}
                />
              </div>
            </section>

            <section className="ev-panel p-6 sm:p-8">
              <h2 className="text-lg font-semibold">Dataset Batches</h2>
              <p className="mt-2 text-sm leading-6 text-slate-400">
                A reservation without an outcome does not prove that a batch is
                currently running.
              </p>
              <div className="mt-5 grid gap-4 lg:grid-cols-3">
                {study.batches.map((batch) => (
                  <article
                    key={batch.dataset}
                    className="ev-soft-panel min-w-0 p-5"
                  >
                    <h3 className="break-all font-semibold">{batch.dataset}</h3>
                    <p className="my-3 break-all font-mono text-xs text-violet-300">
                      {batch.status}
                    </p>
                    <Fields
                      values={{
                        "Planned Cases": batch.planned_cases,
                        "Saved Cases": batch.saved_cases,
                        "Missing Cases": batch.missing_cases,
                        "Reserved Fits": batch.reserved_fits,
                        "Actual Recorded Fits": unknown(batch.actual_fits),
                        "Recorded Case Fits": batch.recorded_case_fits,
                        "Reserved Calls": batch.reserved_calls,
                        "Actual Recorded Calls": unknown(batch.actual_calls),
                        "Recorded Case Calls": batch.recorded_case_calls,
                      }}
                    />
                  </article>
                ))}
              </div>
            </section>

            <section className="ev-panel p-6 sm:p-8">
              <h2 className="text-lg font-semibold">
                Provider &amp; Proposal Evidence
              </h2>
              <p className="mt-2 text-sm leading-6 text-slate-400">
                Evidence from saved cases. Missing cases are reflected in batch
                accounting and excluded comparisons.
              </p>
              {study.cases.length === 0 ? (
                <p className="mt-5 text-sm text-slate-400">
                  No case-level provider or proposal evidence is recorded.
                </p>
              ) : (
                <div className="mt-5 space-y-4">
                  {study.cases.map((entry) => (
                    <details
                      key={`${entry.dataset}-${entry.joint_seed}`}
                      className="ev-soft-panel min-w-0 p-5"
                    >
                      <summary className="cursor-pointer break-words font-semibold">
                        {entry.dataset} · Joint seed {entry.joint_seed} ·{" "}
                        {entry.actual_provider_calls} recorded calls
                      </summary>
                      <div className="mt-5">
                        <Fields
                          values={{
                            "Batch Status":
                              study.batches.find(
                                (batch) => batch.dataset === entry.dataset,
                              )?.status ?? "Not recorded",
                            "Actual Fits": entry.actual_fits,
                            "Actual Provider Calls":
                              entry.actual_provider_calls,
                            "Recorded Provider Seconds":
                              entry.recorded_provider_seconds.toFixed(2),
                            "Proposal Attempts": entry.proposal_counts.attempts,
                            Admitted: entry.proposal_counts.admitted,
                            "Admitted Completed":
                              entry.proposal_counts.admitted_completed,
                            "Admitted Failed":
                              entry.proposal_counts.admitted_failed,
                            "Admitted Without Recorded Evaluation":
                              entry.proposal_counts
                                .admitted_without_recorded_evaluation,
                            "Completed Nonconverged":
                              entry.proposal_counts
                                .admitted_completed_nonconverged,
                            "Winner Pipeline ID":
                              entry.winner_pipeline_id ?? "Not recorded",
                            "Winner LLM Ancestors":
                              entry.winner_llm_ancestor_proposal_ids.length,
                          }}
                        />
                      </div>
                      <Counts
                        label="Provider status counts"
                        counts={entry.provider_status_counts}
                      />
                      <Counts
                        label="Rejection reasons"
                        counts={entry.rejection_reason_counts}
                      />
                      <h4 className="mb-3 mt-5 text-sm font-semibold text-slate-300">
                        Recorded F1 Macro scores
                      </h4>
                      <Fields
                        values={Object.fromEntries(
                          Object.entries(entry.scores).map(([name, value]) => [
                            name,
                            value === null
                              ? "Not recorded"
                              : formatMetric(value),
                          ]),
                        )}
                      />
                      {entry.winner_llm_ancestor_proposal_ids.length > 0 && (
                        <div className="mt-5">
                          <h4 className="text-sm font-semibold text-slate-300">
                            Winner ancestor proposal IDs
                          </h4>
                          <ul className="mt-3 space-y-2">
                            {entry.winner_llm_ancestor_proposal_ids.map(
                              (id) => (
                                <li
                                  key={id}
                                  className="break-all font-mono text-xs text-violet-300"
                                >
                                  {id}
                                </li>
                              ),
                            )}
                          </ul>
                        </div>
                      )}
                      <p className="mt-4 text-sm text-slate-400">
                        Recorded winner ancestry describes provenance, not
                        causal benefit.
                      </p>
                      <div className="mt-5 space-y-3">
                        {entry.comparisons.map((comparison) => (
                          <div
                            key={comparison.baseline}
                            className="border-t border-white/[0.06] pt-3 text-sm text-slate-400"
                          >
                            <p>
                              LLM-guided vs {baselineLabel(comparison.baseline)}
                              :{" "}
                              {comparison.usable
                                ? delta(comparison.llm_minus_baseline)
                                : `Excluded · ${comparison.excluded_reason ?? "Not recorded"}`}
                            </p>
                            {comparison.missing_strategies.length > 0 && (
                              <p className="mt-1">
                                Missing strategies:{" "}
                                {comparison.missing_strategies.join(", ")}
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                      <ul className="mt-5 list-disc space-y-2 pl-5 text-xs leading-5 text-slate-500">
                        {entry.limitations.map((note) => (
                          <li key={note}>{note}</li>
                        ))}
                      </ul>
                    </details>
                  ))}
                </div>
              )}
            </section>

            <section className="ev-panel p-6 sm:p-8">
              <h2 className="text-lg font-semibold">Comparative Evidence</h2>
              <p className="mt-2 text-sm leading-6 text-slate-400">
                Descriptive validation F1 comparisons. Missing or excluded runs
                are not replaced by zero. Shared datasets do not make seeds
                independent.
              </p>
              <div className="mt-5 grid gap-4 lg:grid-cols-2">
                {study.summaries.map((summary) => (
                  <article
                    key={`${summary.dataset}-${summary.baseline}`}
                    className="ev-soft-panel min-w-0 p-5"
                  >
                    <h3 className="break-words font-semibold">
                      {summary.dataset} · LLM-guided vs{" "}
                      {baselineLabel(summary.baseline)}
                    </h3>
                    <p className="mt-3 text-xs text-slate-400">
                      Mean recorded LLM-guided minus{" "}
                      {baselineLabel(summary.baseline)} F1
                    </p>
                    <p className="mb-5 mt-1 font-mono text-xl text-violet-200">
                      {delta(summary.mean_llm_minus_baseline)}
                    </p>
                    <Fields
                      values={{
                        "Planned Runs": summary.planned_runs,
                        "Paired Runs": summary.paired_runs,
                        "Excluded Runs": summary.excluded_runs,
                        "Sample Standard Deviation":
                          summary.sample_std_delta === null
                            ? "Not recorded"
                            : formatMetric(summary.sample_std_delta),
                        "LLM-guided Wins": summary.llm_wins,
                        "Baseline Wins": summary.baseline_wins,
                        Ties: summary.ties,
                        "Practical Reference (F1 Delta)": formatMetric(
                          summary.practical_reference,
                        ),
                      }}
                    />
                    <Counts
                      label="Excluded reasons"
                      counts={summary.excluded_reason_counts}
                    />
                  </article>
                ))}
              </div>
              <details className="mt-6 border-t border-white/[0.06] pt-4">
                <summary className="cursor-pointer text-sm font-semibold text-slate-300">
                  Interpretation Notes
                </summary>
                <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-6 text-slate-400">
                  {study.limitations.map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
              </details>
            </section>
          </>
        )}
      </div>
    </main>
  );
}
