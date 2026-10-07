import Link from "@/components/app-link";

const STEPS = ["Project", "Dataset", "Config", "Run"];

type WorkflowHeaderProps = {
  /** 1-based index of the active step. */
  currentStep: number;
  backHref: string;
  backLabel?: string;
  /** Match the content width of the page below the header. */
  size?: "narrow" | "wide";
};

export default function WorkflowHeader({
  currentStep,
  backHref,
  backLabel = "Back",
  size = "wide",
}: WorkflowHeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-white/[0.06] bg-[#05070f]/80 backdrop-blur-xl">
      <div
        className={`mx-auto flex h-16 w-full items-center justify-between gap-4 px-6 ${
          size === "narrow" ? "max-w-3xl" : "max-w-5xl"
        }`}
      >
        <Link
          href={backHref}
          className="inline-flex items-center gap-2 rounded-lg text-sm text-slate-300 transition hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400/60"
        >
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="h-4 w-4"
            aria-hidden="true"
          >
            <path d="M19 12H5M11 6l-6 6 6 6" />
          </svg>
          {backLabel}
        </Link>

        <nav aria-label="Workflow progress">
          <ol className="flex items-center gap-2 text-[13px] sm:gap-3">
            {STEPS.map((label, index) => {
              const number = index + 1;
              const active = number === currentStep;
              const done = number < currentStep;

              return (
                <li key={label} className="flex items-center gap-2 sm:gap-3">
                  <div
                    className="flex items-center gap-2"
                    aria-current={active ? "step" : undefined}
                  >
                    <span
                      className={`flex h-7 w-7 items-center justify-center rounded-full text-xs font-semibold ${
                        active
                          ? "bg-violet-200 text-[#1b1448] shadow-[0_0_18px_rgba(196,181,253,0.5)]"
                          : done
                            ? "bg-violet-300/60 text-[#1b1448]"
                            : "border border-white/10 bg-slate-800/70 text-slate-300"
                      }`}
                    >
                      {number}
                    </span>

                    <span
                      className={`${active ? "inline" : "hidden sm:inline"} ${
                        active
                          ? "font-medium text-white"
                          : done
                            ? "text-slate-300"
                            : "text-slate-500"
                      }`}
                    >
                      {label}
                    </span>
                  </div>

                  {number < STEPS.length && (
                    <span
                      aria-hidden="true"
                      className={`h-px w-3 sm:w-6 ${
                        done ? "bg-violet-300/40" : "bg-white/15"
                      }`}
                    />
                  )}
                </li>
              );
            })}
          </ol>
        </nav>
      </div>
    </header>
  );
}
