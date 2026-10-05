# Measured-feedback mixed-model pilot

## Scope

Source benchmark:
artifacts/evaluations/multidataset_llm_ablations/6b536eed-079a-4d95-bb7a-aa2775d52db4/summary.json

Source attribution:
artifacts/evaluations/llm_attribution/14fe7165-6390-40d4-a705-31824ed7a5c7.json

Dataset: breast_cancer. Search seeds: 17 and 23.
Provider: Ollama. Reported model: qwen2.5:3b.
Policy: after_measured_feedback. Search space: mixed.
Eight search fits per arm and seed; 48 fits total.
One provider call per guided run; two calls total.
These are development-validation results, not reserved-test results.

## Results

| Seed | Random macro F1 | Mutation-only macro F1 | Guided macro F1 |
| --- | --- | --- | --- |
| 17 | 0.9762277951933125 | 0.9762277951933125 | 0.9762277951933125 |
| 23 | 0.9765221878224974 | 0.9881894873458793 | 0.9881894873458793 |

Guided search tied mutation-only in both runs. Against random search,
it had one win and one tie. These scores match the earlier legacy
mixed-model pilot.

Seed 17's winner was an initial random-forest reference.
Seed 23's winner came from mutation. Both winners had zero recorded
LLM ancestor roots.

## Proposal outcomes

Seed 17 admitted and evaluated one logistic-regression proposal:
numeric scaler none, C=10.0, class_weight balanced, max_iter=5000.
Its validation accuracy was 0.967032967032967 and macro F1 was
0.9649865332820315. It did not converge: the recorded warning reports
the iteration limit was reached. It did not survive selection and
had zero evaluated descendants.

Seed 23 rejected its proposal with ValueError:
"The proposal is outside the benchmark grid."
The old record does not retain the candidate or offending field.
Its exact rejection cause cannot be reconstructed from this evidence.

## Time and interpretation

Provider-call durations were 153.22077945596538 and
161.94874659506604 seconds, totaling approximately 315.17 seconds.
The earlier legacy pilot totaled approximately 102.25 seconds.
Reported prompt token counts were 3578 and 3737 in this pilot.

The observed scheduling change did not improve winning scores in
these two runs and used more provider time. This small pilot does
not establish whether measured-feedback guidance helps generally.
Neither winning pipeline demonstrates an LLM ancestry contribution.

Later regression tests reproduce rejection of numerically equal
C=1 and C=1.0 configurations because their content hashes differ.
This does not establish that numeric formatting caused seed 23's
rejection. New diagnostics and prompt corrections were added after
this pilot and were not used to produce these results.
