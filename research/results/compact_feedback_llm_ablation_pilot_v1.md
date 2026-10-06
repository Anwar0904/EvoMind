# Compact-feedback LLM ablation pilot v1

## Scope

Exploratory development-validation pilot, not a final-test result or
evidence of a consistent LLM advantage.

Code commit: 621566d.
Source benchmark:
artifacts/evaluations/multidataset_llm_ablations/bd7725cd-a5f6-4f84-8fa8-38c66178d384/summary.json

Dataset: breast_cancer; seeds: 17 and 23.
Search space: mixed classification.
Scheduling: after_measured_feedback.
Feedback format: compact.
Provider/model: Ollama, qwen2.5:3b.
Eight evaluations per strategy per seed; 48 actual fits total.
One provider call per guided run; two actual calls total.
Call timeout: 300 seconds.
Generation options: temperature=0, seed=17, num_predict=512, num_ctx=4096.
Duplicate policy: unique_features.

## Validation results

| Seed | Random macro F1 | Mutation-only macro F1 | LLM-guided macro F1 |
| --- | --- | --- | --- |
| 17 | 0.9762277951933125 | 0.9762277951933125 | 0.9765221878224974 |
| 23 | 0.9765221878224974 | 0.9881894873458793 | 0.9881894873458793 |

LLM-guided search beat random in both runs.
It beat mutation-only in seed 17 and tied it in seed 23.
The seed-17 improvement over either baseline was 0.00029439262918495856
macro F1. This is a small observed margin.

## Winner origins and proposal outcomes

Seed 17's winner was a direct LLM proposal, subsequently retained
unchanged. Its recorded lineage operator was llm and its pipeline ID was:
5c22c4033e57fb4e9844c12b2baf00273d89fb7f071e9301a98a995e742095a3

The proposal used random_forest with n_estimators=100, max_depth=8,
min_samples_leaf=1, max_features=sqrt,
class_weight=balanced_subsample, random_state=42, and numeric scaler=none.
It converged with no warnings. Validation accuracy was
0.978021978021978 and macro F1 was 0.9765221878224974.
The accepted response required no numeric normalization.

Seed 23's winner originated from mutation: logistic_regression with
C=0.1, max_iter=5000, class_weight=null, and standard scaling.
The LLM attempt was rejected with diagnostic
request_schema_violation. The stored diagnostics do not identify the
specific violated constraint. Raw response content was not retained.

No winning LLM descendant is established by this pilot.

## Recorded provider usage

| Seed | Prompt tokens | Output tokens | Call seconds | Outcome |
| --- | --- | --- | --- | --- |
| 17 | 2312 | 164 | 142.2210217830725 | valid_grid_proposal |
| 23 | 2414 | 137 | 154.79041447187774 | request_schema_violation |

Totals: 4726 prompt tokens, 301 output tokens, and approximately
297.01 recorded provider seconds. Dollar cost was unavailable.

The previous measured-feedback pilot used 7315 prompt tokens and
approximately 315.17 provider seconds across two calls.
The current pilot therefore observed about 35.4% fewer prompt tokens.
These individual-call timing observations do not establish a reliable
speed improvement.

The comparison spans intervening prompt corrections, numeric
canonicalization, and compact feedback. It does not isolate the effect
of compact feedback alone.

## Interpretation and next steps

This pilot demonstrates that an admitted direct LLM proposal can become
the guided-search winner and outperform both baselines on development
validation in one run. It does not establish statistical significance,
consistent benefit, or performance on reserved test data.

Both favorable and rejected outcomes must remain in subsequent analysis.
Next work should examine the request-schema rejection safely, then use
a fixed experimental protocol with more datasets, seeds, and explicit
quality and cost comparisons. Final evaluation must use frozen winners
and protected test data without tuning on test results.

The saved benchmark was checked unchanged during read-only inspection.

## Diagnostic repeat: known-configuration rejection

A diagnostic repeat on commit 6f87930 used the same dataset, seeds,
search controls, model, and generation options as this pilot.

Source benchmark:
artifacts/evaluations/multidataset_llm_ablations/b0520cf8-0a85-4e96-a26a-715bc37aee4a/summary.json

All three strategy scores matched the original compact-feedback pilot.
Actual totals were 48 search fits and two provider calls.

Seed 17 returned a valid grid proposal without numeric normalization.
Its call used 2312 prompt tokens and 164 output tokens, taking
107.27234404813498 seconds.

Seed 23 failed the request schema with:
- category: excluded_known_configuration
- keyword: not
- instance_path: root
- truncated: false

This confirms that the seed-23 response in this diagnostic repeat matched
an excluded known configuration. The novelty check correctly rejected
it rather than spending another fit on the same configuration.
The call used 2414 prompt tokens and 137 output tokens, taking
95.91742355492897 seconds.

Total recorded provider time was approximately 203.19 seconds.
Token counts matched the previous compact-feedback pilot. Timing varied
between runs and does not establish a reliable latency improvement.

The earlier rejection remains unclassified: its stored hash cannot
reconstruct the response. This repeat does not prove that the earlier
response violated the same constraint.

This is a diagnostic repeat of existing seeds, not additional independent
evidence of effectiveness. The saved benchmark was checked unchanged
during inspection.

Next investigation: communicate novelty restrictions more clearly while
preserving full-set exclusions, fixed call caps, and accounting for every
rejected provider call. No automatic retry or acceptance relaxation was
introduced.
