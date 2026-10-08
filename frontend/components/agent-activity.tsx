import MetricCard from "@/components/metric-card";
import { Fields } from "@/components/evidence-fields";
import { formatMetric } from "@/lib/format";
import type { SearchAgentObservability } from "@/lib/api";

const recorded = (value: number | null) => value ?? "Not recorded";
const yesNo = (value: boolean | null) => value === null ? "Not recorded" : value ? "Yes" : "No";
const proposalLabel = (status: string) => ({
  proposed: "Proposal recorded",
  skipped_duplicate: "Duplicate / already known",
  failed: "Proposal generation failed",
}[status] ?? status);

export default function AgentActivity({ activity }: { activity: SearchAgentObservability }) {
  const attempts = activity.generations.reduce((sum, generation) => sum + generation.proposal_attempt_count, 0);
  const admitted = activity.generations.reduce((sum, generation) => sum + generation.admitted_count, 0);
  const winner = activity.winner;
  const origin = typeof winner.origin?.operator === "string" ? winner.origin.operator : "Not recorded";

  return <section id="agent-activity" className="ev-panel min-w-0 p-6 sm:p-8" aria-labelledby="agent-activity-heading">
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div><p className="text-xs uppercase tracking-[0.18em] text-violet-300">Recorded search evidence</p>
        <h2 id="agent-activity-heading" className="mt-2 text-xl font-semibold">Agent Activity</h2></div>
      <span className="rounded-full border border-white/10 px-3 py-1 text-xs text-slate-300">{activity.llm_enabled ? "LLM guidance enabled" : "LLM guidance not used"}</span>
    </div>
    <p className="mt-3 text-sm leading-6 text-slate-400">{activity.llm_enabled
      ? "Recorded guidance, proposal outcomes, and pipeline lineage from this search."
      : "LLM guidance was not used for this search."}</p>

    {activity.llm_enabled ? <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-3 [&_.text-xl]:break-all">
      <MetricCard label="Scheduling Policy" value={activity.scheduling_policy} />
      <MetricCard label="Feedback Format" value={activity.feedback_format} />
      <MetricCard label="Proposal Attempts" value={String(attempts)} />
      <MetricCard label="Admitted" value={String(admitted)} />
      <MetricCard label="Unique Evaluations" value={String(activity.recorded_unique_evaluations)} />
      <MetricCard label="Provider Telemetry" value={activity.provider_telemetry_available ? "Separate evidence required" : "Unavailable"} />
    </div> : <div className="mt-6"><Fields values={{
      "LLM Guidance": "Not used", "Search Strategy": "Evolutionary mutation",
      Generations: activity.completed_generations, "Recorded Evaluations": activity.total_evaluations,
      "Proposal Attempts": attempts, "Provider Telemetry": "Not recorded for this search",
    }} /></div>}

    {activity.llm_enabled && <>
      <h3 className="mb-4 mt-8 font-semibold">Generation Guidance</h3>
      {activity.generations.length === 0 && <p className="text-sm text-slate-400">No completed generation activity is recorded.</p>}
      <ol className="space-y-4">{activity.generations.map(generation => <li key={generation.generation} className="ev-soft-panel p-5">
        <h4 className="mb-4 font-semibold">Generation {generation.generation}</h4>
        <Fields values={generation.guidance ? {
          Policy: generation.guidance.policy, "Guidance Requested": yesNo(generation.guidance.request_proposals),
          Reason: generation.guidance.reason, "Feedback Format": generation.feedback_format,
          "Maximum Proposals": generation.guidance.max_proposals,
          "Measured Before Guidance": recorded(generation.guidance.measured_count),
          "Parent Count": recorded(generation.guidance.parent_count),
          "Remaining Evaluations": recorded(generation.guidance.remaining_evaluations),
          "Remaining Calls": recorded(generation.guidance.remaining_calls),
          "Evaluation Cap": recorded(generation.guidance.evaluation_cap),
          "Reserved Descendant Evaluations": recorded(generation.guidance.reserved_descendant_evaluations),
        } : { "Guidance Scheduling": "Legacy / no explicit schedule recorded", "Feedback Format": generation.feedback_format }} />
        <div className="mt-4 border-t border-white/[0.06] pt-4"><Fields values={{
          "Proposal Attempts": generation.proposal_attempt_count, "Proposals Recorded": generation.proposed_count,
          Admitted: generation.admitted_count, Failed: generation.failed_count, Duplicates: generation.skipped_duplicate_count,
          "New Evaluations": generation.new_evaluations, "Total Evaluations": generation.total_evaluations,
        }} /></div>
      </li>)}</ol>
    </>}

    <h3 className="mb-4 mt-8 font-semibold">Proposal Activity</h3>
    {activity.proposals.length === 0 ? <p className="text-sm text-slate-400">No LLM proposal activity is recorded for this search.</p>
      : <ol className="grid gap-4 lg:grid-cols-2">{activity.proposals.map((proposal, index) => <li key={`${proposal.generation}-${proposal.attempt_index}`} className="ev-soft-panel min-w-0 p-5">
        <h4 className="mb-4 font-semibold">Proposal #{index + 1}</h4>
        <Fields values={{
          Generation: proposal.generation, "Attempt Index": proposal.attempt_index, "Parent Index": proposal.parent_index,
          Status: proposalLabel(proposal.proposal_status), Admission: proposal.admitted ? "Admitted to population" : "Not admitted",
          Evaluation: proposal.evaluation_status, "Pipeline ID": proposal.pipeline_id ?? "Not recorded",
          ...(proposal.error_type !== null ? { "Error Type": proposal.error_type } : {}),
          "F1 Macro": proposal.metrics?.f1_macro == null ? "Not recorded" : formatMetric(proposal.metrics.f1_macro),
          Accuracy: proposal.metrics?.accuracy == null ? "Not recorded" : formatMetric(proposal.metrics.accuracy),
          Converged: yesNo(proposal.converged),
          "First Evaluated": proposal.first_evaluated_generation === null ? "Not recorded" : `Generation ${proposal.first_evaluated_generation}`,
          "Evaluation Predates Proposal": yesNo(proposal.evaluation_predates_proposal),
          "Evaluated Descendants": proposal.evaluated_descendant_ids.length,
        }} />
        {proposal.evaluated_descendant_ids.length > 0 && <details className="mt-4 text-sm text-slate-400">
          <summary className="cursor-pointer">Evaluated descendant IDs</summary>
          <ul className="mt-3 space-y-2">{proposal.evaluated_descendant_ids.map(id => <li key={id} className="break-all font-mono text-xs">{id}</li>)}</ul>
        </details>}
      </li>)}</ol>}

    <div className="ev-soft-panel mt-8 min-w-0 border-violet-400/20 p-5">
      <h3 className="mb-4 font-semibold text-violet-200">Winner Provenance</h3>
      <Fields values={{
        "Pipeline ID": winner.pipeline_id ?? "Not recorded", Origin: origin,
        "LLM Ancestors": winner.llm_ancestor_proposal_ids.length, "Evaluation Recorded": yesNo(winner.evaluation_recorded),
        "F1 Macro": winner.metrics?.f1_macro == null ? "Not recorded" : formatMetric(winner.metrics.f1_macro),
        Accuracy: winner.metrics?.accuracy == null ? "Not recorded" : formatMetric(winner.metrics.accuracy),
      }} />
      <p className="mt-4 text-sm leading-6 text-slate-400">{winner.llm_ancestor_proposal_ids.length > 0
        ? "The recorded lineage of the winning pipeline contains LLM-originated ancestor proposals. Lineage records provenance, not causal evidence of improved performance."
        : "No recorded LLM proposal appears in the winner's ancestry."}</p>
      {winner.llm_ancestor_proposal_ids.length > 0 && <ul aria-label="LLM ancestor proposal IDs" className="mt-3 space-y-2">
        {winner.llm_ancestor_proposal_ids.map(id => <li key={id} className="break-all font-mono text-xs text-violet-300">{id}</li>)}
      </ul>}
    </div>

    <div className="mt-6 text-sm leading-6 text-slate-400"><h3 className="font-semibold text-slate-200">Provider telemetry</h3>
      <p>{activity.provider_telemetry_available ? "Provider telemetry requires separately recorded study evidence." : "Not available for this search record."}</p>
      <p className="mt-1">Provider-call timing, token usage, and rejection telemetry are only shown when supported by separately recorded study evidence.</p>
    </div>
    <details className="mt-6 border-t border-white/[0.06] pt-4">
      <summary className="cursor-pointer text-sm font-semibold text-slate-300">Interpretation Notes</summary>
      <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-6 text-slate-400">{activity.limitations.map((note, index) => <li key={index}>{note}</li>)}</ul>
      <p className="mt-3 text-sm text-slate-400">Recorded unique evaluations: {activity.recorded_unique_evaluations}. Evaluations outside completed generation history: {activity.evaluations_outside_completed_history}.</p>
    </details>
  </section>;
}
