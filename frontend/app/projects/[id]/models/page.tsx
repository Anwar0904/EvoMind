"use client";

import Link from "@/components/app-link";
import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import MetricCard from "@/components/metric-card";
import RegisteredModelCard from "@/components/registered-model";
import { fetchRegisteredModels, fetchRegisteredModel, ModelRegistryApiError, type RegisteredModel } from "@/lib/api";

export default function ProjectModelsPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [entries, setEntries] = useState<{ projectId: string; models: RegisteredModel[] } | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true); setError(null);
      try {
        const models = await fetchRegisteredModels(id, controller.signal);
        const selectedId = window.location.hash.startsWith("#model-") ? window.location.hash.slice(7) : null;
        if (selectedId) {
          const selected = await fetchRegisteredModel(id, selectedId, controller.signal);
          const index = models.findIndex(entry => entry.id === selected.id);
          if (index >= 0) models[index] = selected;
        }
        if (controller.signal.aborted) return;
        setEntries({ projectId: id, models });
      } catch (cause) {
        if (controller.signal.aborted) return;
        setEntries(null);
        if (cause instanceof ModelRegistryApiError && cause.status === 401) { router.replace("/login"); return; }
        setError(cause instanceof ModelRegistryApiError && cause.status === 404 ? "Project or registered model not found." : "Unable to load the model registry. Please retry.");
      } finally { if (!controller.signal.aborted) setLoading(false); }
    }
    void load();
    return () => controller.abort();
  }, [id, router, retry]);
  const models = entries?.projectId === id ? entries.models : [];
  function updateModel(updated: RegisteredModel) {
    setEntries(current => current?.projectId === id ? { ...current, models: current.models.map(entry => entry.id === updated.id ? updated : entry) } : current);
  }
  return <main className="min-h-screen bg-[#070b16] text-white">
    <header className="border-b border-white/[0.06] bg-[#080d18]"><nav aria-label="Project navigation" className="mx-auto flex max-w-6xl flex-wrap items-center gap-5 px-6 py-5 text-sm">
      <Link href={`/projects/${id}`} className="font-semibold">← Project</Link>
      <Link href={`/projects/${id}/datasets`} className="text-slate-400">Datasets</Link>
      <Link href={`/projects/${id}/evolution`} className="text-slate-400">Evolution</Link>
      <Link href={`/projects/${id}/models`} aria-current="page" className="text-violet-300">Model Registry</Link>
    </nav></header>
    <section className="mx-auto max-w-6xl space-y-6 px-6 py-10 sm:py-12">
      <div className="flex flex-wrap items-start justify-between gap-4"><div><p className="text-xs uppercase tracking-[0.18em] text-violet-400">Project records</p>
        <h1 className="mt-2 text-3xl font-semibold">Model Registry</h1>
        <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">Verified model artifacts indexed for this project. Registration does not imply deployment or production approval.</p>
      </div><button disabled={loading} onClick={() => setRetry(value => value + 1)} className="rounded-lg border border-white/10 px-4 py-2 text-sm disabled:opacity-50">Refresh models</button></div>
      {loading && <p role="status" className="text-sm text-slate-400">Loading model registry…</p>}
      {error && <p role="alert" className="rounded-xl border border-rose-400/20 p-5 text-sm text-rose-300">{error}</p>}
      {!loading && !error && <>
        <div className="grid gap-3 sm:grid-cols-3"><MetricCard label="Registry Entries" value={models.length} />
          <MetricCard label="Active Models" value={models.filter(entry => entry.status === "registered").length} />
          <MetricCard label="Retired Models" value={models.filter(entry => entry.status === "retired").length} /></div>
        {models.length === 0 ? <section className="ev-panel p-8"><h2 className="text-lg font-semibold">No registered models yet</h2>
          <p className="mt-3 text-sm leading-6 text-slate-400">A best validation pipeline is search evidence. Registration requires verified existing final-evaluation and fitted-model evidence.</p>
          <Link href={`/projects/${id}/evolution`} className="mt-4 inline-block text-sm text-violet-300">View evolution runs →</Link></section>
          : <section className="space-y-4" aria-label="Registry entries"><h2 className="text-lg font-semibold">Registry Entries</h2>
            {models.map(model => <RegisteredModelCard key={model.id} model={model} onRetired={updateModel} />)}</section>}
      </>}
    </section>
  </main>;
}
