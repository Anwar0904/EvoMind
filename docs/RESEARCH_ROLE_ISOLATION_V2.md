# Research role isolation v2

The experiment asks whether measured scores/diagnostics improve LLM pipeline
guidance. It does not evaluate the whole product agent workflow.

Use `backend.evaluation.research_variants_v2.run_variant` for research arms:

| Variant | Search mode | Measured LLM feedback |
|---|---|---|
| evolution | evolution | off |
| random_selection | random | off |
| pool_without_feedback | pool | off |
| pool_with_feedback | pool | on |
| proposal_without_feedback | proposal | off |
| proposal_with_feedback | proposal | on |

The entry point fixes each arm's mode and feedback policy. Overrides are rejected.
Non-LLM arms reject supplied clients. Guided arms receive a gateway allowing only
the pipeline_guidance role. Planner, critic, researcher, data-scientist and
supervisor calls through that gateway are rejected before provider invocation.
The direct runner does not invoke product agents. Their existing modules remain
unchanged; this does not implement new deterministic versions of those agents.

Feedback-off arms remove measured scores and failure diagnostics from the LLM
payload; dataset summaries, allowed choices and novelty exclusions remain. The
search engine still uses scores for evolution in every arm. Novelty exclusions
and candidate pools are influenced by earlier search decisions, so this isolates
explicit measured feedback, not every indirect effect of search history.

The audit logs role, prompt hash, attempt number, provider return/error and elapsed
time. Returned responses may still be rejected by the engine. Provider failures
consume the call cap; no retries. Result digests include policy and call audit.
Audit elapsed times mean complete run records need not be byte-identical, even
when candidate decisions reproduce.

This is isolation inside the direct research runner/gateway, not a global firewall
against arbitrary code calling a provider. It is not a six-arm study ledger,
final-test evaluator, process deadline, persisted-record validator or token meter.
Those safeguards and a frozen protocol remain required before a live study.
Tests use small local fits and fake providers. They establish implementation
behavior, not that feedback improves model performance.
