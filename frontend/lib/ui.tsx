import type { CSSProperties } from "react";

/** Dark navy page background with soft violet / indigo glows. */
export const pageBackgroundStyle: CSSProperties = {
  backgroundImage:
    "radial-gradient(ellipse 55% 45% at 90% 100%, rgba(91,50,200,0.26), transparent 70%), radial-gradient(ellipse 50% 40% at 5% 0%, rgba(40,50,140,0.22), transparent 70%)",
};

const focusRing =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-300/70 focus-visible:ring-offset-2 focus-visible:ring-offset-[#05070f]";

/** Violet -> indigo gradient call-to-action. Add height / padding at the call site. */
export const primaryButtonClass = `inline-flex items-center justify-center gap-2 rounded-xl border border-white/20 bg-linear-to-r from-violet-500 to-indigo-500 font-semibold text-white shadow-[0_0_36px_rgba(124,92,255,0.45)] transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50 disabled:shadow-none disabled:hover:brightness-100 ${focusRing}`;

/** Quiet outlined button. Add height / padding at the call site. */
export const secondaryButtonClass = `inline-flex items-center justify-center gap-2 rounded-xl border border-white/10 bg-white/[0.04] font-medium text-slate-200 transition hover:bg-white/[0.08] hover:text-white disabled:cursor-not-allowed disabled:opacity-50 ${focusRing}`;

/** Text input / textarea / select. Add height and vertical padding at the call site. */
export const fieldClass =
  "w-full rounded-xl border border-blue-400/30 bg-[#0c1328] px-4 text-[15px] text-white placeholder:text-slate-500 transition focus:border-violet-400/70 focus:outline-none focus:ring-4 focus:ring-violet-500/15";

/** Standard dark card. */
export const panelClass =
  "rounded-2xl border border-white/[0.08] bg-[#0b1020]/90";

/**
 * Turns an API `detail` value into a readable message.
 * Handles plain strings and FastAPI validation arrays ([{ msg }, ...]).
 */
export function getErrorMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        const msg = (item as { msg?: unknown } | null)?.msg;
        return typeof msg === "string" ? msg : null;
      })
      .filter((msg): msg is string => Boolean(msg));

    if (messages.length > 0) {
      return messages.join(" ");
    }
  }

  return fallback;
}
