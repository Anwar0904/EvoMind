"use client";

import Link from "@/components/app-link";
import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import WorkflowHeader from "@/components/workflow-header";
import StatusBadge from "@/components/status-badge";
import { score, stopLabel } from "@/components/evolution-view";
import { EvolutionApiError, EvolutionRun, fetchEvolutionRuns } from "@/lib/api";

export default function EvolutionRunsPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [runs, setRuns] = useState<EvolutionRun[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function load() {
      try {
        const data = await fetchEvolutionRuns(id, controller.signal);
        if (controller.signal.aborted) return;
        setRuns(data); setError(null);
        if (data.some(run => ["queued", "running"].includes(run.status))) timer = setTimeout(load, 2000);
      } catch (cause) {
        if (controller.signal.aborted) return;
        if (cause instanceof EvolutionApiError && cause.status === 401) { router.replace("/login"); return; }
        setError(cause instanceof Error ? cause.message : "Unable to load evolution runs.");
      }
    }
    void load();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [id, router, retry]);
  return <main className="min-h-screen bg-[#070b16] text-white">
    <WorkflowHeader currentStep={5} backHref={`/projects/${id}`} />
    <section className="mx-auto max-w-5xl px-6 py-10 sm:py-12">
      <div className="flex flex-wrap items-start justify-between gap-5">
        <div><p className="text-xs uppercase tracking-[0.18em] text-violet-400">Evolution platform</p><h1 className="mt-2 text-3xl font-semibold">Evolution Runs</h1><p className="mt-2 text-sm text-slate-400">Population-based pipeline optimization</p></div>
        <Link href={`/projects/${id}/datasets`} className="ev-primary-button px-5 py-3 text-sm">Start Evolution Search <span aria-hidden>→</span></Link>
      </div>
      <p className="mt-5 text-sm text-slate-500">Choose a dataset, select the classification target, then choose Evolution search in Configure.</p>
      {error && <div role="alert" className="mt-6 rounded-lg border border-rose-400/20 p-4 text-sm text-rose-300">{error} <button className="ml-3 underline" onClick={() => setRetry(value => value + 1)}>Retry</button></div>}
      {runs === null && !error && <p className="mt-10 text-slate-400">Loading evolution runs…</p>}
      {runs?.length === 0 && <div className="ev-panel mt-8 p-8 text-center"><h2 className="text-xl font-semibold">No evolution runs yet.</h2><p className="mx-auto mt-3 max-w-md text-sm leading-6 text-slate-400">Run an evolutionary search after configuring a valid classification dataset and baseline pipeline.</p></div>}
      <div className="mt-8 space-y-4">{runs?.map(run => <article key={run.id} className="ev-panel p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3"><h2 className="text-sm font-medium">Search <span className="font-mono text-slate-400">{run.search_id.slice(0, 8)}</span></h2><StatusBadge status={run.status} /></div>
        <dl className="mt-5 grid gap-4 sm:grid-cols-3">{[["Generations", `${run.completed_generations} / ${run.configuration.max_generations}`], ["Evaluations", `${run.total_evaluations} / ${run.configuration.max_evaluations}`], ["Best F1 Macro", score(run.best_f1_macro)]].map(([label, value]) => <div key={label}><dt className="text-xs text-slate-400">{label}</dt><dd className="mt-1 text-lg font-semibold">{value}</dd></div>)}</dl>
        {run.stop_reason && <p className="mt-4 text-xs text-slate-400">{stopLabel(run.stop_reason)} · {run.stop_reason}</p>}
        {run.last_error && <p className="mt-3 break-words text-sm text-rose-300">{run.last_error}</p>}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-4"><time className="text-xs text-slate-500" dateTime={run.created_at}>{new Date(run.created_at).toLocaleString()}</time><Link href={`/projects/${id}/evolution/${run.id}`} className="text-sm text-violet-300 hover:text-white">{["queued", "running"].includes(run.status) ? "View Progress" : "View Evolution"} →</Link></div>
      </article>)}</div>
    </section>
  </main>;
}
