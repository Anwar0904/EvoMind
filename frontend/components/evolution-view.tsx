import MetricCard from "@/components/metric-card";
import { EvolutionBestCandidate, EvolutionGenerationSummary } from "@/lib/api";

export const score = (value: number | null | undefined) => value == null ? "—" : value.toFixed(4);
export const stopLabel = (reason: string | null) => ({
  max_generations: "Completed normally · generation limit",
  max_evaluations: "Completed by evaluation budget",
  search_timeout: "Completed by time budget",
}[reason ?? ""] ?? reason ?? "—");

function object(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown> : {};
}
function valueLabel(value: unknown) {
  return value === undefined ? "—" : value === null ? "None" :
    typeof value === "object" ? JSON.stringify(value) : String(value);
}

export function Fields({ values }: { values: Record<string, unknown> }) {
  return <dl className="grid gap-4 sm:grid-cols-2">{Object.entries(values).map(([label, value]) =>
    <div key={label} className="min-w-0"><dt className="text-xs text-slate-400">{label}</dt>
      <dd className="mt-1 break-all font-mono text-sm text-slate-200">{valueLabel(value)}</dd></div>)}</dl>;
}

export function BestPipeline({ candidate }: { candidate: EvolutionBestCandidate }) {
  const preprocessing = object(candidate.pipeline.preprocessing);
  const numeric = object(preprocessing.numeric);
  const categorical = object(preprocessing.categorical);
  const model = object(candidate.pipeline.model);
  return <section id="best-pipeline" className="ev-panel scroll-mt-6 p-6 sm:p-8">
    <p className="text-xs uppercase tracking-[0.16em] text-violet-300">Best validation pipeline</p>
    <h2 className="mt-2 text-xl font-semibold">Best validation pipeline discovered by this search.</h2>
    <p className="mt-2 text-sm text-slate-400">Selected on validation performance. Model registration and final held-out evaluation are separate steps.</p>
    <div className="mt-6 grid gap-3 sm:grid-cols-3">
      <MetricCard label="F1 Macro" value={score(candidate.metrics.f1_macro)} />
      <MetricCard label="Accuracy" value={score(candidate.metrics.accuracy)} />
      <MetricCard label="Converged" value={candidate.converged ? "Yes" : "No"} />
    </div>
    <div className="mt-6"><Fields values={{ "Pipeline ID": candidate.pipeline_id }} /></div>
    <h3 className="mt-6 text-sm font-semibold text-slate-200">Preprocessing</h3>
    <div className="mt-3 grid gap-4 sm:grid-cols-2">
      <div className="ev-soft-panel p-4"><h4 className="mb-3 text-sm text-violet-300">Numeric</h4><Fields values={{ Imputer: numeric.imputer, Scaler: numeric.scaler }} /></div>
      <div className="ev-soft-panel p-4"><h4 className="mb-3 text-sm text-violet-300">Categorical</h4><Fields values={{ Imputer: categorical.imputer, Encoder: categorical.encoder, "Unknown handling": categorical.handle_unknown }} /></div>
    </div>
    <h3 className="mt-6 text-sm font-semibold text-slate-200">Model · {valueLabel(model.name)}</h3>
    <div className="mt-3 ev-soft-panel p-4"><Fields values={object(model.hyperparameters)} /></div>
    <details className="mt-6 border-t border-white/[0.06] pt-4"><summary className="cursor-pointer text-sm text-slate-400">View raw pipeline JSON</summary>
      <pre className="mt-4 overflow-auto rounded-lg bg-black/20 p-4 text-xs text-slate-300">{JSON.stringify(candidate.pipeline, null, 2)}</pre></details>
  </section>;
}

export function GenerationTrajectory({ generations }: { generations: EvolutionGenerationSummary[] }) {
  const points = generations.filter((g) => g.best_f1_macro !== null);
  if (points.length < 2) return null;
  const coordinates = points.map((g, index) => `${40 + index * 520 / (points.length - 1)},${150 - g.best_f1_macro! * 120}`).join(" ");
  return <div className="ev-soft-panel mb-5 p-4">
    <h3 className="text-sm text-slate-200">Validation F1 Macro by generation</h3>
    <svg viewBox="0 0 600 190" className="mt-3 w-full" role="img" aria-label={points.map(g => `Generation ${g.generation}: ${score(g.best_f1_macro)}`).join("; ")}>
      <text x="0" y="34" fill="#94a3b8" fontSize="12">1.0</text><text x="0" y="154" fill="#94a3b8" fontSize="12">0.0</text>
      <path d="M40 30H560M40 150H560" stroke="#334155" fill="none" />
      <polyline points={coordinates} fill="none" stroke="#a78bfa" strokeWidth="2" />
      {points.map((g, index) => <g key={g.generation}><circle cx={40 + index * 520 / (points.length - 1)} cy={150 - g.best_f1_macro! * 120} r="4" fill="#c4b5fd" />
        <text x={40 + index * 520 / (points.length - 1)} y="180" textAnchor="middle" fill="#94a3b8" fontSize="12">Gen {g.generation}</text></g>)}
    </svg>
  </div>;
}
