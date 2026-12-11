# EvoMind

A research framework for LLM-guided evolutionary search over tabular
machine-learning pipelines, with a local browser workflow for CSV data.

## Verified browser workflow

- Upload CSV data and review the target, task and feature types.
- Run bounded classification or regression search.
- Review validation results.
- Separately confirm reserved-test evaluation.
- Export and download a fitted model.
- Predict new CSV rows and download predictions as JSON.

Classification and regression demonstrations were verified locally.
These browser demonstrations used zero LLM calls.

See [workflow verification](docs/BROWSER_WORKFLOW_VERIFICATION.md)
and [CSV prediction instructions](docs/CSV_PREDICTION_UI.md).

## Research findings

The documented v2.1 matched pool-selection study compared random selection,
Qwen2.5:3B without feedback, and Qwen2.5:3B with measured feedback.

It reports 45 completed arms across three datasets and five seeds:
1,350 fold fits and 30 study model calls, excluding readiness probes.

Feedback-guided selection had a small mean development CV advantage over
random selection. This did not translate into a mean holdout advantage.
The findings do not establish a consistent LLM benefit.

- [Development study](research/results/pool_selection_study_v2_1.md)
- [Holdout results](research/results/pool_selection_holdout_results_v2_1.md)
- [Candidate-contribution analysis](research/results/pool_selection_warm_start_analysis_v2_1.md)

## Research execution

Use the [v2.1 operating guide](docs/DISCOVERY_V2_1.md) for model-bound
research execution, readiness evidence, frozen plans and durable reservations.

Preserve original receipts and failed attempts. Do not automatically retry
failed research runs or reuse reserved-test results to tune models.

## Scope and limitations

Local workflow verification does not establish production readiness.
Research conclusions are limited to the tested model, datasets and budget.
Repeated seeds reuse observations; they are not independent datasets.

The [architecture document](docs/ARCHITECTURE.md) describes the planned
architecture and ownership boundaries; it is not a completion checklist.
