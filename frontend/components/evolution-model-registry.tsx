"use client";

import Link from "@/components/app-link";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { fetchRegisteredModels, ModelRegistryApiError, registerModel, type RegisteredModel } from "@/lib/api";
import { RetireModel } from "@/components/registered-model";

export default function EvolutionModelRegistry({ projectId, evolutionRunId, runStatus }: { projectId: string; evolutionRunId: string; runStatus: string }) {
  const router = useRouter();
  const [model, setModel] = useState<RegisteredModel | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true); setError(null); setNotice(null);
      try {
        const entries = await fetchRegisteredModels(projectId, controller.signal);
        if (!controller.signal.aborted) setModel(entries.find(entry => entry.evolution_run_id === evolutionRunId) ?? null);
      } catch (cause) {
        if (controller.signal.aborted) return;
        if (cause instanceof ModelRegistryApiError && cause.status === 401) { router.replace("/login"); return; }
        setError(cause instanceof ModelRegistryApiError && cause.status === 404 ? "Project registry is unavailable." : "Unable to load model registry state.");
      } finally { if (!controller.signal.aborted) setLoading(false); }
    }
    void load();
    return () => controller.abort();
  }, [projectId, evolutionRunId, router, retry]);
  async function register() {
    setBusy(true); setError(null); setNotice(null);
    try { setModel(await registerModel(projectId, evolutionRunId)); }
    catch (cause) {
      if (cause instanceof ModelRegistryApiError) {
        if (cause.status === 401) { router.replace("/login"); return; }
        if (cause.status === 409) { setNotice("Verified final-model evidence is unavailable for this evolution run. A validation winner alone cannot be registered."); return; }
        setError(cause.status === 404 ? "Source evolution run or project is unavailable."
          : cause.status === 500 ? "Stored model evidence is invalid or inconsistent. Registration could not be verified."
            : "Unable to register this model. Please retry.");
      } else setError("Unable to connect to the model registry API.");
    } finally { setBusy(false); }
  }
  return <section id="evolution-model-registry" className="ev-panel min-w-0 p-6" aria-live="polite">
    <div className="flex flex-wrap items-start justify-between gap-3"><h2 className="text-lg font-semibold">Model Registry</h2>
      <Link href={`/projects/${projectId}/models`} className="text-sm text-violet-300">Project models →</Link></div>
    {loading ? <p className="mt-3 text-sm text-slate-400">Loading model registry state…</p> : <>
      {model ? <><p className="mt-3 font-semibold text-violet-200">{model.status === "retired" ? "Retired" : "Registered"}</p>
        <p className="mt-2 break-all font-mono text-sm text-slate-300">{model.model_id}</p>
        <Link href={`/projects/${projectId}/models#model-${model.id}`} className="mt-3 inline-block text-sm text-violet-300 underline">View model evidence</Link>
        <div className="mt-4"><RetireModel key={model.id} model={model} onRetired={setModel} /></div></>
        : !error && <><p className="mt-3 font-semibold">Not registered</p>
          <p className="mt-2 text-sm text-slate-400">No registered model exists for this evolution run.</p>
          <p className="mt-2 text-xs leading-5 text-slate-500">Registration requires existing verified final-model evidence, including a reserved held-out evaluation and fitted artifact.</p>
          {runStatus === "completed" && <button disabled={busy} onClick={() => void register()} className="ev-primary-button mt-4 px-4 py-2 text-sm disabled:opacity-50">{busy ? "Verifying evidence…" : "Register existing evidence"}</button>}
        </>}
      {notice && <p role="status" className="mt-4 rounded-lg border border-amber-400/20 p-4 text-sm text-amber-200">{notice}</p>}
      {error && <p role="alert" className="mt-4 text-sm text-rose-300">{error}</p>}
      <button disabled={busy} onClick={() => setRetry(value => value + 1)} className="mt-4 text-xs text-slate-400 underline disabled:opacity-50">Refresh registry state</button>
    </>}
  </section>;
}
