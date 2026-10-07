"use client";

import Link from "@/components/app-link";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import StatusBadge from "@/components/status-badge";
import { downloadProjectReport, fetchProjectReport, ProjectReportApiError, type ProjectReport } from "@/lib/api";

function metric(value: number | null | undefined) { return value == null ? "Not recorded" : value.toFixed(4); }
function formatDate(value: string | null) {
  return value ? new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(value)) : "Not recorded";
}
function shortId(value: string | null) { return !value ? "Not recorded" : value.length > 16 ? `${value.slice(0, 8)}…${value.slice(-6)}` : value; }
function Identity({ value }: { value: string | null }) {
  return <span title={value ?? ""} className="min-w-0 break-all font-mono text-xs text-slate-300">{shortId(value)}</span>;
}
const rowClass = "block min-w-0 rounded-lg border border-white/[0.06] bg-white/[0.02] p-4 transition hover:border-violet-400/20";

export default function ProjectDashboard({ projectId }: { projectId: string }) {
  const router = useRouter();
  const [report, setReport] = useState<ProjectReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true); setError(null);
      try {
        const data = await fetchProjectReport(projectId, controller.signal);
        if (!controller.signal.aborted) setReport(data);
      } catch (cause) {
        if (controller.signal.aborted) return;
        setReport(null);
        if (cause instanceof ProjectReportApiError && cause.status === 401) { router.replace("/login"); return; }
        setError(cause instanceof ProjectReportApiError
          ? cause.status === 404 ? "Project report is unavailable." : cause.message
          : "Unable to connect to the EvoMind API.");
      } finally { if (!controller.signal.aborted) setLoading(false); }
    }
    void load();
    return () => controller.abort();
  }, [projectId, router, retry]);
  async function handleExportReport() {
    setExporting(true); setExportError(null);
    try {
      const blob = await downloadProjectReport(projectId);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `evomind-project-${projectId}-report.json`;
      document.body.appendChild(anchor);
      try { anchor.click(); } finally {
        anchor.remove();
        // Give the browser time to start reading the download before releasing it.
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
    } catch (cause) {
      if (cause instanceof ProjectReportApiError && cause.status === 401) { router.replace("/login"); return; }
      setExportError(cause instanceof ProjectReportApiError ? cause.message : "Unable to export project report.");
    } finally { setExporting(false); }
  }
  const latestModel = report?.recent_models[0] ?? null;
  const base = `/projects/${projectId}`;
  return <section id="project-dashboard" className="mt-8 space-y-6" aria-label="Project report" aria-live="polite">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <p className="text-xs text-slate-400">{report && !loading ? `Report generated ${formatDate(report.generated_at)}` : "Persisted project activity"}</p>
      <div className="flex flex-wrap items-center gap-4">
      <button type="button" disabled={exporting} onClick={() => void handleExportReport()} className="rounded-lg border border-white/10 px-4 py-2 text-sm text-violet-200 disabled:opacity-50">{exporting ? "Exporting…" : "Export Report"}</button>
      <button disabled={loading} onClick={() => setRetry(value => value + 1)} className="text-sm text-violet-300 underline disabled:opacity-50">Refresh dashboard</button>
      </div>
    </div>
    {loading && <div role="status"><span className="sr-only">Loading project report…</span><div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">{[0, 1, 2, 3].map(item => <div key={item} className="h-28 animate-pulse rounded-xl border border-white/[0.06] bg-white/[0.025]" />)}</div></div>}
    {exportError && <p role="alert" className="rounded-xl border border-rose-400/20 p-5 text-sm text-rose-300">{exportError}</p>}
    {error && <p role="alert" className="rounded-xl border border-rose-400/20 bg-rose-400/[0.06] p-5 text-sm text-rose-300">{error}</p>}
    {report && !loading && !error && <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4" aria-label="Project summaries">
        <Link href={`${base}/datasets`} className="ev-panel min-w-0 p-5"><h2 className="text-sm text-slate-400">Datasets</h2><p className="mt-3 text-3xl font-semibold">{report.datasets.dataset_count}</p><p className="mt-2 text-sm text-slate-400">{report.datasets.dataset_version_count} immutable versions</p></Link>
        <div className="ev-panel min-w-0 p-5"><h2 className="text-sm text-slate-400">Experiments</h2><p className="mt-3 text-3xl font-semibold">{report.experiments.total}</p><p className="mt-2 text-sm text-slate-400">{report.experiments.completed} completed · {report.experiments.failed} failed</p><p className="mt-1 text-xs text-slate-500">{report.experiments.queued} queued · {report.experiments.running} running</p></div>
        <Link href={`${base}/evolution`} className="ev-panel min-w-0 p-5"><h2 className="text-sm text-slate-400">Evolution Runs</h2><p className="mt-3 text-3xl font-semibold">{report.evolution.total}</p><p className="mt-2 text-sm text-slate-400">{report.evolution.completed} completed · {report.evolution.failed} failed</p><p className="mt-1 text-xs text-slate-500">{report.evolution.queued} queued · {report.evolution.running} running</p></Link>
        <Link href={`${base}/models`} className="ev-panel min-w-0 p-5"><h2 className="text-sm text-slate-400">Registered Models</h2><p className="mt-3 text-3xl font-semibold">{report.models.registered}</p><p className="mt-2 text-sm text-slate-400">{report.models.retired} retired · {report.models.total} total entries</p></Link>
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <article className="ev-panel min-w-0 p-6" aria-label="Best validation result"><p className="text-xs uppercase tracking-widest text-violet-400">Best Validation Result</p><h2 className="mt-2 text-lg font-semibold">Evolution Search</h2>
          {report.evolution.best_validation_f1_macro === null ? <p className="mt-5 text-sm text-slate-400">No completed evolution run has recorded validation performance yet.</p> : <>
            <p className="mt-5 text-xs text-slate-400">Validation Macro F1</p><p className="mt-1 font-mono text-3xl text-violet-200">{metric(report.evolution.best_validation_f1_macro)}</p>
            <p className="mt-5 text-xs text-slate-400">Pipeline</p><Identity value={report.evolution.best_pipeline_id} />
            {report.evolution.best_evolution_run_id && <Link href={`${base}/evolution/${report.evolution.best_evolution_run_id}`} className="mt-5 block text-sm text-violet-300">View source evolution run</Link>}
          </>}
          <p className="mt-5 text-xs leading-5 text-slate-400">Development/validation evidence only. This is not final held-out performance.</p>
        </article>
        <article className="ev-panel min-w-0 p-6" aria-label="Latest registry evidence"><p className="text-xs uppercase tracking-widest text-violet-400">Model Registry</p><h2 className="mt-2 text-lg font-semibold">Latest Registry Evidence</h2>
          {latestModel ? <><div className="mt-5 flex flex-wrap items-center justify-between gap-3"><Identity value={latestModel.model_id} /><StatusBadge status={latestModel.status} /></div>
            <div className="mt-5 grid gap-4 sm:grid-cols-2"><div className="ev-soft-panel p-4"><p className="text-xs text-slate-400">Validation F1</p><p className="mt-2 font-mono text-lg">{metric(latestModel.validation_metrics.f1_macro)}</p></div><div className="ev-soft-panel p-4"><p className="text-xs text-slate-400">Final-Test F1</p><p className="mt-2 font-mono text-lg">{metric(latestModel.final_test_metrics.f1_macro)}</p></div></div>
          </> : <p className="mt-5 text-sm text-slate-400">No verified model has been registered for this project.</p>}
          <Link href={`${base}/models`} className="mt-5 block text-sm text-violet-300">Open Model Registry</Link><p className="mt-5 text-xs leading-5 text-slate-400">Final-test evidence is displayed separately from search validation evidence.</p>
        </article>
      </div>
      <div className="grid gap-6 xl:grid-cols-3">
        <article className="ev-panel min-w-0 p-6" aria-label="Recent experiments"><h2 className="text-lg font-semibold">Recent Experiments</h2><p className="mt-1 text-sm text-slate-400">Latest persisted experiment activity.</p>
          {report.recent_experiments.length === 0 && <p className="mt-5 text-sm text-slate-400">No experiments recorded yet.</p>}
          <div className="mt-5 space-y-3">{report.recent_experiments.map(row => <Link key={row.id} href={`${base}/experiments/${row.id}`} className={rowClass}><div className="flex flex-wrap items-center justify-between gap-3"><Identity value={row.id} /><StatusBadge status={row.status} /></div><p className="mt-3 text-xs text-slate-400">{formatDate(row.created_at)}</p></Link>)}</div>
        </article>
        <article className="ev-panel min-w-0 p-6" aria-label="Recent evolution"><h2 className="text-lg font-semibold">Recent Evolution</h2>
          {report.recent_evolution_runs.length === 0 && <p className="mt-5 text-sm text-slate-400">No evolution runs recorded yet.</p>}
          <div className="mt-5 space-y-3">{report.recent_evolution_runs.map(row => <Link key={row.id} href={`${base}/evolution/${row.id}`} className={rowClass}><div className="flex flex-wrap items-center justify-between gap-3"><Identity value={row.id} /><StatusBadge status={row.status} /></div><p className="mt-3 text-xs text-slate-400">{row.completed_generations} generations · {row.total_evaluations} evaluations</p><p className="mt-2 text-xs text-slate-300">Validation F1: {metric(row.best_f1_macro)}</p><p className="mt-2 text-xs text-slate-400">{formatDate(row.created_at)}</p></Link>)}</div>
        </article>
        <article className="ev-panel min-w-0 p-6" aria-label="Recent models"><h2 className="text-lg font-semibold">Recent Models</h2>
          {report.recent_models.length === 0 && <p className="mt-5 text-sm text-slate-400">No models registered yet.</p>}
          <div className="mt-5 space-y-3">{report.recent_models.map(row => <Link key={row.id} href={`${base}/models#model-${row.id}`} className={rowClass}><div className="flex flex-wrap items-center justify-between gap-3"><Identity value={row.model_id} /><StatusBadge status={row.status} /></div><p className="mt-3 text-xs text-slate-300">Validation F1: {metric(row.validation_metrics.f1_macro)}</p><p className="mt-2 text-xs text-slate-300">Final-Test F1: {metric(row.final_test_metrics.f1_macro)}</p><p className="mt-2 text-xs text-slate-400">{formatDate(row.created_at)}</p></Link>)}</div>
        </article>
      </div>
      <section className="ev-panel p-6"><p className="text-xs uppercase tracking-widest text-amber-300">Interpretation</p><h2 className="mt-2 text-lg font-semibold">Reporting Boundaries</h2><ul className="mt-4 space-y-2 text-sm leading-6 text-slate-400">{report.limitations.map(text => <li key={text}>{text}</li>)}</ul></section>
    </>}
  </section>;
}
