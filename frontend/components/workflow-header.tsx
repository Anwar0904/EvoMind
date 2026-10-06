import Link from "next/link";

import WorkflowStepper from "@/components/workflow-stepper";

export default function WorkflowHeader({
  currentStep,
  backHref,
}: {
  currentStep: number;
  backHref?: string;
}) {
  return (
    <header
      className="
        flex
        min-h-16
        items-center
        border-b
        border-white/[0.06]
        bg-[#080d19]/92
        px-5
        backdrop-blur-xl
        sm:px-7
      "
    >
      <div className="mx-auto flex w-full max-w-6xl items-center">
        <div className="w-12 shrink-0 sm:w-24">
          {backHref ? (
            <Link
              href={backHref}
              className="
                inline-flex
                items-center
                gap-2
                text-xs
                text-slate-500
                transition
                hover:text-white
              "
            >
              <span aria-hidden="true">←</span>
              Back
            </Link>
          ) : (
            <Link href="/" className="text-sm font-semibold text-white">
              EvoMind
            </Link>
          )}
        </div>

        <div className="flex flex-1 justify-center">
          <WorkflowStepper currentStep={currentStep} />
        </div>

        <div className="w-12 sm:w-24" />
      </div>
    </header>
  );
}
