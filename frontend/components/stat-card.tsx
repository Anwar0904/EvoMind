import type { ReactNode } from "react";

export default function StatCard({
  label,
  value,
  description,
  icon,
}: {
  label: string;
  value: string | number;
  description?: string;
  icon?: ReactNode;
}) {
  return (
    <div className="rounded-2xl border border-white/8 bg-[#101622] p-5 shadow-[0_18px_50px_rgba(0,0,0,0.18)]">
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-sm text-slate-500">{label}</p>

          <p className="mt-3 text-3xl font-semibold tracking-tight text-white">
            {value}
          </p>
        </div>

        {icon && (
          <div className="rounded-xl border border-violet-400/10 bg-violet-500/10 p-2.5 text-violet-300">
            {icon}
          </div>
        )}
      </div>

      {description && (
        <p className="mt-3 text-xs leading-5 text-slate-500">{description}</p>
      )}
    </div>
  );
}
