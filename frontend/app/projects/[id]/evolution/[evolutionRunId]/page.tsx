"use client";

import Link from "@/components/app-link";
import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import MetricCard from "@/components/metric-card";
import StatusBadge from "@/components/status-badge";
import WorkflowHeader from "@/components/workflow-header";
import AgentActivity from "@/components/agent-activity";
import EvolutionModelRegistry from "@/components/evolution-model-registry";
import { BestPipeline, Fields, GenerationTrajectory, score, stopLabel } from "@/components/evolution-view";
import { EvolutionApiError, EvolutionRun, EvolutionProgress, EvolutionResult, SearchAgentObservability, fetchEvolutionRun, fetchEvolutionProgress, fetchEvolutionResult, fetchSearchAgentObservability } from "@/lib/api";

type Snapshot = { run: EvolutionRun; progress: EvolutionProgress; result: EvolutionResult };
export default function EvolutionDetailPage() {
  const { id, evolutionRunId } = useParams<{ id: string; evolutionRunId: string }>();
  const router = useRouter();
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [observability, setObservability] = useState<SearchAgentObservability | null>(null);
  const [observabilityLoading, setObservabilityLoading] = useState(true);
  const [observabilityError, setObservabilityError] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function loadObservability() {
      setObservabilityLoading(true);
      setObservability(null);
      setObservabilityError(null);
      try {
        const activity = await fetchSearchAgentObservability(id, evolutionRunId, controller.signal);
        if (!controller.signal.aborted) setObservability(activity);
      } catch (cause) {
        if (controller.signal.aborted) return;
        if (cause instanceof EvolutionApiError && cause.status === 401) { router.replace("/login"); return; }
        if (!(cause instanceof EvolutionApiError && cause.status === 404)) {
          setObservabilityError(cause instanceof EvolutionApiError
            ? "Unable to load recorded agent activity." : "Unable to connect to the observability API.");
        }
      } finally {
        if (!controller.signal.aborted) setObservabilityLoading(false);
      }
    }
    async function load() {
      try {
        const [run, progress, result] = await Promise.all([
          fetchEvolutionRun(id, evolutionRunId, controller.signal),
          fetchEvolutionProgress(id, evolutionRunId, controller.signal),
          fetchEvolutionResult(id, evolutionRunId, controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setSnapshot({ run, progress, result }); setError(null);
        if (["queued", "running"].includes(progress.status)) timer = setTimeout(load, 2000);
        else if (["completed", "failed"].includes(progress.status)) await loadObservability();
      } catch (cause) {
        if (controller.signal.aborted) return;
        if (cause instanceof EvolutionApiError && cause.status === 401) { router.replace("/login"); return; }
        setError(cause instanceof Error ? cause.message : "Unable to load evolution state.");
        if (!(cause instanceof EvolutionApiError && cause.status === 404)) timer = setTimeout(load, 2000);
      }
    }
    void load();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [id, evolutionRunId, router, retry]);
  const run = snapshot?.run;
  const progress = snapshot?.progress;
  const result = snapshot?.result;
  return <main className="min-h-screen bg-[#070b16] text-white">
    <WorkflowHeader currentStep={5} backHref={`/projects/${id}/evolution`} />
    <section className="mx-auto max-w-5xl space-y-6 px-6 py-10 sm:py-12">
      <div className="flex flex-wrap items-start justify-between gap-4"><div><p className="text-xs uppercase tracking-[0.18em] text-violet-400">Evolution platform</p><h1 className="mt-2 text-3xl font-semibold">Evolution Progress</h1><p className="mt-2 text-sm text-slate-400">Bounded search · measured validation performance</p></div>{progress && <StatusBadge status={progress.status} />}</div>
      {error && <div role="alert" className="rounded-lg border border-rose-400/20 p-4 text-sm text-rose-300">{error}{snapshot && " Displaying the last retrieved state."} <button onClick={() => setRetry(value => value + 1)} className="ml-3 underline">Retry</button></div>}
      {!snapshot && !error && <p className="text-slate-400">Loading evolution state…</p>}
      {run && progress && result && <>
        <div aria-live="polite" className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard label="Status" value={progress.status.toUpperCase()} />
          <MetricCard label="Completed Generations" value={`${progress.completed_generations} / ${progress.max_generations}`} />
          <MetricCard label="Evaluations" value={`${progress.total_evaluations} / ${progress.max_evaluations}`} />
          <MetricCard label="Best F1 Macro" value={score(progress.best_f1_macro)} />
        </div>
        {progress.status === "failed" ? <section role="alert" className="rounded-xl border border-rose-400/20 bg-rose-400/[0.05] p-6"><h2 className="text-lg font-semibold text-rose-300">Evolution Search Failed</h2><p className="mt-2 break-words text-sm text-rose-200">{progress.error ?? result.error ?? "No error details are available."}</p><p className="mt-4 text-sm text-slate-400">Last completed generation: {progress.completed_generations} · Evaluations completed: {progress.total_evaluations} · Best F1 before failure: {score(progress.best_f1_macro)}</p></section>
          : ["queued", "running"].includes(progress.status) ? <section className="ev-panel p-6"><h2 className="font-semibold">{progress.status === "queued" ? "Evolution queued" : "Evolution in progress"}</h2><p className="mt-2 text-sm leading-6 text-slate-400">Completed Generations: {progress.completed_generations} · Evaluations: {progress.total_evaluations} / {progress.max_evaluations} · Current Best F1: {score(progress.best_f1_macro)}</p><p className="mt-2 text-xs text-slate-500">Counters update from persisted checkpoints every two seconds. Evaluation and time budgets may stop the search before the generation limit.</p>{progress.error && <p className="mt-3 break-words text-sm text-amber-300">Last worker error: {progress.error}</p>}</section>
          : <section className="ev-panel p-6"><h2 className="font-semibold">{stopLabel(result.stop_reason ?? progress.stop_reason)}</h2><p className="mt-2 text-sm text-slate-400">Completed generations are measured progress. The requested generation count is a ceiling.</p></section>}
        <section className="ev-panel p-6"><h2 className="mb-5 text-lg font-semibold">Generation Progress</h2>
          <GenerationTrajectory generations={result.generations} />
          {result.generations.length === 0 ? <p className="text-sm leading-6 text-slate-400">{result.result_available ? "No generation summaries are available." : "Generation summaries appear when the terminal result is saved. Checkpoint counters are shown above."}</p> : <ol className="space-y-4">{result.generations.map(generation => <li key={generation.generation} className="ev-soft-panel p-5"><div className="mb-4 flex items-center justify-between gap-3"><h3 className="font-semibold">Generation {generation.generation}</h3><span className="text-sm text-violet-300">F1 Macro {score(generation.best_f1_macro)}</span></div><Fields values={{ Candidates: generation.candidate_count, Successful: generation.successful_count, Failed: generation.failed_count, Survivors: generation.survivor_count, "New Evaluations": generation.new_evaluations, "Total Evaluations": generation.total_evaluations }} /></li>)}</ol>}
        </section>
        {result.result_available && result.best_candidate ? <BestPipeline candidate={result.best_candidate} /> : <section className="ev-panel p-6"><h2 className="font-semibold">Best Validation Pipeline</h2><p className="mt-2 text-sm text-slate-400">{progress.status === "failed" ? "No terminal best-pipeline result was saved. Preserved checkpoint progress is shown above." : "The best validation pipeline will appear after the terminal search result is saved."}</p></section>}
        <EvolutionModelRegistry key={`${id}-${evolutionRunId}`} projectId={id} evolutionRunId={evolutionRunId} runStatus={progress.status} />
        {observability && observability.evolution_run_id === evolutionRunId ? <AgentActivity activity={observability} />
          : <section className="ev-panel p-6" aria-live="polite"><h2 className="font-semibold">Agent Activity</h2>
            {observabilityError ? <p role="alert" className="mt-2 text-sm text-rose-300">{observabilityError} <button onClick={() => setRetry(value => value + 1)} className="ml-2 underline">Retry</button></p>
              : <p className="mt-2 text-sm text-slate-400">{["queued", "running"].includes(progress.status)
                ? "Recorded agent activity will be available after the terminal search result is saved."
                : observabilityLoading ? "Loading recorded agent activity…" : "No terminal agent activity record is available for this search."}</p>}
          </section>}
        <section className="ev-panel p-6"><h2 className="mb-5 text-lg font-semibold">Run State &amp; Provenance</h2><Fields values={{ Strategy: run.strategy, "Job Status": progress.job_status, "Stop Reason": result.stop_reason ?? progress.stop_reason, "Execution Time": result.duration_seconds == null ? "—" : `${result.duration_seconds.toFixed(2)} seconds`, "Search ID": run.search_id, "Evolution Run ID": run.id, "Dataset Version ID": run.dataset_version_id, "Pipeline Version ID": run.pipeline_version_id, "Evaluation Protocol ID": run.evaluation_protocol_id, "Random Seed": run.random_seed, "Created At": new Date(run.created_at).toLocaleString(), "Search Time Budget": `${run.configuration.search_timeout_seconds} seconds` }} /></section>
        <Link className="inline-block text-sm text-violet-300" href={`/projects/${id}/evolution`}>← All evolution runs</Link>
      </>}
    </section>
  </main>;
}
