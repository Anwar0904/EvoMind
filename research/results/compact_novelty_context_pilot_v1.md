# Compact novelty-context pilot v1

## Scope

Exploratory development-validation pilot on commit 8c58442.
This reuses previously inspected seeds and is not independent confirmation
of effectiveness or a reserved-test evaluation.

Source benchmark:
artifacts/evaluations/multidataset_llm_ablations/9a78485b-5ac8-4d82-8257-6e35a2e1eb2f/summary.json

Dataset: breast_cancer; search seeds: 17 and 23.
Mixed classification search space.
Scheduling: after_measured_feedback; feedback format: compact.
Prompt revision: compact_known_configurations_v1.
Provider/model: Ollama, qwen2.5:3b.
Generation options: temperature=0, seed=17, num_predict=512, num_ctx=4096.
Duplicate policy: unique_features; call timeout: 300 seconds.
Actual totals: 48 search fits and two provider calls.

## Validation scores

| Seed | Random | Mutation-only | LLM-guided |
| --- | --- | --- | --- |
| 17 | 0.9762277951933125 | 0.9762277951933125 | 0.9762277951933125 |
| 23 | 0.9765221878224974 | 0.9881894873458793 | 0.9881894873458793 |

Guided search tied mutation-only in both runs.
Against random, it recorded one win and one tie.
The previous compact-feedback seed-17 advantage disappeared.

## Proposal outcomes

Both provider calls returned valid grid proposals. Neither was rejected
as an excluded known configuration in this pilot.

Seed 17 proposed logistic_regression with C=1.0, max_iter=5000,
class_weight=null, and numeric scaler=none.
It converged without warnings. Validation accuracy was
0.9560439560439561 and macro F1 was 0.9535714285714285.
It did not become the winner.

Seed 23 proposed logistic_regression with C=10.0, max_iter=5000,
class_weight=null, and numeric scaler=none.
Validation accuracy was 0.9560439560439561 and macro F1 was
0.9530443756449949. It reached the iteration limit and did not converge,
so it was excluded from survivor selection.

The winning pipelines were a standard-scaled reference-style random
forest in seed 17 and standard-scaled logistic regression with C=0.1
in seed 23. Neither winning specification matched its direct LLM proposal.
Winning ancestry was not separately audited for this report.

## Provider usage

| Seed | Prompt tokens | Output tokens | Call seconds |
| --- | --- | --- | --- |
| 17 | 3246 | 137 | 141.23798233107664 |
| 23 | 3369 | 138 | 142.9376117249485 |

Totals: 6615 prompt tokens, 275 output tokens, and approximately
284.18 recorded provider seconds.

The preceding compact-feedback diagnostic repeat used 4726 prompt tokens
and approximately 203.19 seconds. This pilot used about 40% more prompt
tokens. Individual timing comparisons do not establish reliable latency
effects.

## Interpretation

The revised prompt produced two admissible proposals in this pilot,
compared with one accepted proposal and one duplicate rejection in the
preceding diagnostic repeat. Two calls cannot establish a reliable
reduction in duplicate proposals.

Acceptance did not translate into better selected validation scores.
The extra context increased prompt usage, and one proposal failed to
converge. No consistent LLM benefit is established.

Keep duplicate rejection and convergence eligibility intact. Preserve
this unfavorable quality result alongside earlier favorable outcomes.

## Next research step

Freeze and identify experimental variants before broader evaluation.
Specify datasets, seeds, budgets, quality and cost outcomes, failure
handling, and analysis in advance. Distinguish exploratory development
runs from subsequent evaluation, and do not treat repeated runs of these
seeds as additional independent evidence.

Use frozen winners for protected final-test evaluation without tuning
on test results. Avoid further prompt selection based solely on these
two development seeds.

The saved source benchmark was checked unchanged during inspection.
