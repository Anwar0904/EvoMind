import { formatEvidenceValue } from "@/lib/format";

export function Fields({ values }: { values: Record<string, unknown> }) {
  return <dl className="grid gap-4 sm:grid-cols-2">{Object.entries(values).map(([label, value]) =>
    <div key={label} className="min-w-0"><dt className="text-xs text-slate-400">{label}</dt>
      <dd className="mt-1 break-all font-mono text-sm text-slate-200">{formatEvidenceValue(value)}</dd></div>)}</dl>;
}
