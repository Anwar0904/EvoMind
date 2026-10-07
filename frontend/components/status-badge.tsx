type Tone = {
  pill: string;
  dot: string;
  pulse?: boolean;
};

const tones: Record<string, Tone> = {
  success: {
    pill: "border-emerald-400/25 bg-emerald-400/10 text-emerald-300",
    dot: "bg-emerald-400",
  },
  progress: {
    pill: "border-violet-400/30 bg-violet-500/15 text-violet-300",
    dot: "bg-violet-400",
    pulse: true,
  },
  queued: {
    pill: "border-slate-400/20 bg-slate-400/10 text-slate-400",
    dot: "bg-slate-400",
  },
  danger: {
    pill: "border-rose-400/25 bg-rose-400/10 text-rose-300",
    dot: "bg-rose-400",
  },
  neutral: {
    pill: "border-slate-600/30 bg-slate-500/10 text-slate-300",
    dot: "bg-slate-400",
  },
};

function getTone(normalized: string): Tone {
  if (
    normalized === "completed" ||
    normalized === "validated" ||
    normalized === "registered" ||
    normalized === "ready" ||
    normalized === "active"
  ) {
    return tones.success;
  }

  if (
    normalized === "processing" ||
    normalized === "running" ||
    normalized === "analyzing"
  ) {
    return tones.progress;
  }

  if (normalized === "queued") {
    return tones.queued;
  }

  if (normalized === "failed" || normalized === "rejected") {
    return tones.danger;
  }

  return tones.neutral;
}

export default function StatusBadge({ status }: { status: string }) {
  const tone = getTone(status.toLowerCase());

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium capitalize leading-none ${tone.pill}`}
    >
      <span className="relative flex h-1.5 w-1.5">
        {tone.pulse && (
          <span
            className={`absolute inline-flex h-full w-full rounded-full opacity-60 motion-safe:animate-ping ${tone.dot}`}
          />
        )}
        <span
          className={`relative inline-flex h-1.5 w-1.5 rounded-full ${tone.dot}`}
        />
      </span>

      {status}
    </span>
  );
}
