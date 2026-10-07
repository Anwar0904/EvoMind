"use client";

import Link from "@/components/app-link";
import { useState } from "react";
import { useRouter } from "next/navigation";
import { Fields, score } from "@/components/evolution-view";
import StatusBadge from "@/components/status-badge";
import { ModelRegistryApiError, retireModel, type RegisteredModel } from "@/lib/api";

export function RetireModel({ model, onRetired }: { model: RegisteredModel; onRetired: (model: RegisteredModel) => void }) {
  const router = useRouter();
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  async function retire() {
    setBusy(true); setError(null);
    try {
      onRetired(await retireModel(model.project_id, model.id));
      setConfirming(false);
    } catch (cause) {
      if (cause instanceof ModelRegistryApiError && cause.status === 401) { router.replace("/login"); return; }
      setError(cause instanceof ModelRegistryApiError && cause.status === 404
        ? "Registered model or project is unavailable." : "Unable to retire this model. Please retry.");
    } finally { setBusy(false); }
  }
  if (model.status === "retired") return <p className="text-sm text-slate-400">Retired. Artifact and provenance remain recorded.</p>;
  return <div>
    {!confirming ? <button onClick={() => setConfirming(true)} className="rounded-lg border border-amber-400/20 px-4 py-2 text-sm text-amber-200">Retire model</button>
      : <div role="group" aria-label="Confirm retirement" className="rounded-lg border border-amber-400/20 p-4">
        <p className="text-sm font-semibold">Retire this model?</p>
        <p className="mt-2 text-sm text-slate-400">The entry becomes inactive. Its artifact, metrics, and provenance are retained.</p>
        <div className="mt-4 flex flex-wrap gap-3">
          <button autoFocus disabled={busy} onClick={() => { setConfirming(false); setError(null); }} className="rounded-lg border border-white/10 px-4 py-2 text-sm disabled:opacity-50">Cancel</button>
          <button disabled={busy} onClick={() => void retire()} className="rounded-lg border border-amber-400/30 px-4 py-2 text-sm text-amber-200 disabled:opacity-50">{busy ? "Retiring…" : "Confirm retirement"}</button>
        </div>
      </div>}
    {error && <p role="alert" className="mt-3 text-sm text-rose-300">{error}</p>}
  </div>;
}

export default function RegisteredModelCard({ model, onRetired }: { model: RegisteredModel; onRetired: (model: RegisteredModel) => void }) {
  return <article id={`model-${model.id}`} className="ev-panel min-w-0 scroll-mt-6 p-6 sm:p-8">
    <div className="flex flex-wrap items-start justify-between gap-3"><div className="min-w-0">
      <h3 className="text-lg font-semibold">Model ID</h3><p className="mt-2 break-all font-mono text-sm text-violet-300">{model.model_id}</p>
    </div><StatusBadge status={model.status} /></div>
    <div className="mt-6 grid gap-4 sm:grid-cols-2">
      <section aria-label="Validation evidence" className="ev-soft-panel p-5"><h4 className="mb-4 font-semibold">Validation Evidence</h4>
        <Fields values={{ "Validation F1 Macro": score(model.validation_metrics.f1_macro), "Validation Accuracy": score(model.validation_metrics.accuracy) }} />
        <p className="mt-3 text-xs text-slate-500">Development/search selection evidence.</p></section>
      <section aria-label="Final-test evidence" className="ev-soft-panel p-5"><h4 className="mb-4 font-semibold">Final-Test Evidence</h4>
        <Fields values={{ "Final Test F1 Macro": score(model.final_test_metrics.f1_macro), "Final Test Accuracy": score(model.final_test_metrics.accuracy), "Test Protocol": model.test_protocol_id }} />
        <p className="mt-3 text-xs text-slate-500">Recorded reserved held-out evaluation.</p></section>
    </div>
    <div className="mt-6"><Fields values={{ "Dataset Version": model.dataset_version_id, "Pipeline ID": model.pipeline_id,
      "Registered At": new Date(model.created_at).toLocaleString(), "Retired At": model.retired_at === null ? "Not retired" : new Date(model.retired_at).toLocaleString(),
    }} /></div>
    <div className="mt-5"><p className="text-xs text-slate-400">Source Evolution Run</p>
      <Link href={`/projects/${model.project_id}/evolution/${model.evolution_run_id}`} className="mt-1 inline-block break-all font-mono text-sm text-violet-300 underline">{model.evolution_run_id}</Link></div>
    <details className="mt-6 border-t border-white/[0.06] pt-4"><summary className="cursor-pointer text-sm font-semibold text-slate-300">Provenance hashes and record details</summary>
      <div className="mt-4"><Fields values={{ "Registry Entry ID": model.id, "Search ID": model.search_id, "Schema Version": model.schema_version,
        "Fitted Payload SHA-256": model.pipeline_sha256, "Model Manifest SHA-256": model.model_manifest_sha256,
        "Source Search SHA-256": model.source_search_sha256, "Source Final Evaluation SHA-256": model.source_final_sha256,
        "Model Link Created At": new Date(model.model_link_created_at).toLocaleString(),
        "Final Evaluation Created At": new Date(model.final_evaluation_created_at).toLocaleString(), "Updated At": new Date(model.updated_at).toLocaleString(),
      }} /></div></details>
    <div className="mt-6 border-t border-white/[0.06] pt-5"><RetireModel key={model.id} model={model} onRetired={onRetired} /></div>
  </article>;
}
