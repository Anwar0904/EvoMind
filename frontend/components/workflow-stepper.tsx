type WorkflowStep = {
  label: string;
};

const defaultSteps: WorkflowStep[] = [
  {
    label: "Project",
  },
  {
    label: "Dataset",
  },
  {
    label: "Configure",
  },
  {
    label: "Run",
  },
  { label: "Evolution" },
  { label: "Best Pipeline" },
];

export default function WorkflowStepper({
  currentStep,
  steps = defaultSteps,
}: {
  currentStep: number;
  steps?: WorkflowStep[];
}) {
  return (
    <div className="flex min-w-0 items-center">
      {steps.map((step, index) => {
        const number = index + 1;
        const active = number === currentStep;
        const complete = number < currentStep;

        return (
          <div key={step.label} className="flex min-w-0 items-center">
            <div className="flex items-center gap-2">
              <div
                className={`
                  flex
                  h-5
                  w-5
                  shrink-0
                  items-center
                  justify-center
                  rounded-full
                  border
                  text-[10px]
                  font-semibold
                  transition
                  ${
                    active
                      ? "border-violet-300 bg-violet-400 text-[#090d18]"
                      : complete
                        ? "border-violet-400/60 bg-violet-500/20 text-violet-200"
                        : "border-slate-700 bg-[#0c1220] text-slate-600"
                  }
                `}
              >
                {number}
              </div>

              <span
                className={`
                  hidden
                  text-[11px]
                  lg:inline
                  ${
                    active
                      ? "font-medium text-slate-100"
                      : complete
                        ? "text-slate-400"
                        : "text-slate-600"
                  }
                `}
              >
                {step.label}
              </span>
            </div>

            {index !== steps.length - 1 && (
              <div
                className={`
                  mx-1
                  h-px
                  w-2
                  sm:mx-3
                  sm:w-6
                  ${complete ? "bg-violet-500/50" : "bg-slate-800"}
                `}
              />
            )}
          </div>
        );
      })}
    </div>
  );
}
