export default function StatusBadge({ status }: { status: string }) {
  const normalized = status.toLowerCase();

  const style =
    normalized === "completed" ||
    normalized === "ready" ||
    normalized === "active"
      ? "border-emerald-500/20 bg-emerald-500/10 text-emerald-300"
      : normalized === "running" || normalized === "processing"
        ? "border-blue-500/20 bg-blue-500/10 text-blue-300"
        : normalized === "failed" || normalized === "rejected"
          ? "border-red-500/20 bg-red-500/10 text-red-300"
          : normalized === "queued"
            ? "border-amber-500/20 bg-amber-500/10 text-amber-300"
            : "border-slate-600/30 bg-slate-800/50 text-slate-400";

  return (
    <span
      className={`inline-flex rounded-full border px-2.5 py-1 text-xs font-medium capitalize ${style}`}
    >
      {status}
    </span>
  );
}
