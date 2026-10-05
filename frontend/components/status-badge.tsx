export default function StatusBadge({ status }: { status: string }) {
  const normalized = status.toLowerCase();

  let styles = "border-slate-600/30 bg-slate-500/10 text-slate-300";

  if (
    normalized === "completed" ||
    normalized === "validated" ||
    normalized === "registered" ||
    normalized === "ready" ||
    normalized === "active"
  ) {
    styles = "border-emerald-400/25 bg-emerald-400/10 text-emerald-300";
  }

  if (
    normalized === "processing" ||
    normalized === "running" ||
    normalized === "analyzing"
  ) {
    styles = "border-violet-400/30 bg-violet-500/12 text-violet-300";
  }

  if (normalized === "queued") {
    styles = "border-slate-400/20 bg-slate-400/8 text-slate-400";
  }

  if (normalized === "failed" || normalized === "rejected") {
    styles = "border-rose-400/25 bg-rose-400/10 text-rose-300";
  }

  return (
    <span
      className={`
        inline-flex
        items-center
        gap-1.5
        rounded-md
        border
        px-2
        py-1
        text-[11px]
        font-medium
        capitalize
        ${styles}
      `}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current opacity-80" />

      {status}
    </span>
  );
}
