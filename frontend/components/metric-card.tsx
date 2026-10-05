import type { ReactNode } from "react";

export default function MetricCard({
  label,
  value,
  detail,
  icon,
}: {
  label: string;
  value: string | number;
  detail?: string;
  icon?: ReactNode;
}) {
  return (
    <div className="ev-soft-panel p-4">
      <div className="flex items-start gap-3">
        {icon && (
          <div
            className="
              flex
              h-9
              w-9
              shrink-0
              items-center
              justify-center
              rounded-lg
              border
              border-violet-400/15
              bg-violet-500/8
              text-violet-300
            "
          >
            {icon}
          </div>
        )}

        <div className="min-w-0">
          <div className="text-xl font-semibold tracking-tight text-white">
            {value}
          </div>

          <div className="mt-0.5 text-xs text-slate-400">{label}</div>

          {detail && (
            <div className="mt-1 text-[11px] text-slate-600">{detail}</div>
          )}
        </div>
      </div>
    </div>
  );
}
