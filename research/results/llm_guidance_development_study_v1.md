# LLM guidance development study v1

## Scope

Frozen implementation: b5b700ce29ac8c4e65e052aadbbb3d9210b4fd34.
Protocol: research/experiments/llm_guidance_development_protocol_v1.md.

Three datasets, five joint seeds (101, 103, 107, 109, 113),
and three strategies: random, mutation-only, and LLM-guided.
Mixed logistic-regression/random-forest grid; compact feedback;
guidance after measured feedback; Ollama qwen2.5:3b.
Generation options: temperature 0, seed 17, num_predict 512,
num_ctx 8192. Maximum two provider calls per guided case.

All 15 cases completed. Reserved cap: 720 fits and 30 matrix calls.
Actual usage: 706 fits and 30 matrix calls.
The separate readiness generation is outside these matrix totals.

## Validation score comparisons

Primary comparison: guided minus mutation-only validation macro F1.

| Dataset | Mean delta | Guided wins | Baseline wins | Ties |
| --- | ---: | ---: | ---: | ---: |
| Iris | 0 | 0 | 0 | 5 |
| Wine | 0 | 0 | 0 | 5 |
| Breast Cancer | 0 | 0 | 0 | 5 |

Secondary comparison: guided minus random validation macro F1.

| Dataset | Mean delta | Guided wins | Baseline wins | Ties |
| --- | ---: | ---: | ---: | ---: |
| Iris | 0.0083006536 | 1 | 0 | 4 |
| Wine | 0 | 1 | 1 | 3 |
| Breast Cancer | -0.0000836142 | 0 | 1 | 4 |

No comparisons were excluded. Results are descriptive development
evidence, not proof of general performance or statistical equivalence.
Reserved test performance was not evaluated in this analysis.

## Proposal outcomes and attribution

Of 30 calls, 12 produced valid admitted proposals and 18 were rejected.
All 18 rejection diagnostics identified excluded known configurations:
Iris 5, Wine 6, Breast Cancer 7.

All 12 admitted proposals selected logistic regression.
Eleven selected no numeric scaling; one selected standard scaling.
All admitted proposals had completed evaluations; one did not converge.

Two selected winners originated from LLM proposals, both on Iris.
Both matched the corresponding mutation-only score.
The other 13 winners had no recorded LLM ancestry.
There were zero evaluations outside completed generation history.
Recorded ancestry describes provenance, not causal benefit.

## Recorded search durations

| Dataset | Mutation-only seconds | Guided seconds |
| --- | ---: | ---: |
| Iris | 300.6331 | 1467.1510 |
| Wine | 290.9485 | 1359.2888 |
| Breast Cancer | 262.5170 | 1276.8132 |
| Total | 854.0985 | 4103.2531 |

Guided search duration was approximately 4.8 times mutation-only.
Recorded provider-call duration totalled 3206.1845 seconds.
Provider-reported token counts totalled 101248 input and 4134 output.
These timings describe the observed local runtime, not all hardware.
No dollar cost was recorded; local computation is not cost-free.

## Fit-cap accounting

Iris and Wine each used 240 fits. Breast Cancer used 226.
For Breast Cancer seeds 103, 107, and 113, both evolutionary arms
stopped at max_generations with 14, 12, and 15 fits respectively.
Other runs reached max_evaluations. Unused fit capacity is not a failure
and does not authorize rerunning the frozen cases.

## Conclusions and next improvement

The current configuration showed no best-validation-score advantage
over mutation-only while adding substantial runtime.
The clearest measured problem is repeated known configurations.
Accepted proposals also showed limited model-family diversity.

Preserve this baseline. Next, design and test selection from an explicit
bounded set of unseen configurations, retaining strict validation.
Treat this as a hypothesis to test, not a guaranteed improvement.
Keep proposal-quality, selective-calling, and provider comparisons
separate so their effects can be assessed.
Freeze controls and budgets before new live experiments.
Broader datasets and independent evaluation remain necessary.

## Retained evidence

Ledger: artifacts/evaluations/llm_guidance_development_v1.
Final report:
artifacts/evaluations/study_reports/development_v1_after_all_runs.json.

Source result directories under the ledger's results directory:
- Iris: 6dd5b25d-a37d-4f43-91d7-01680e260081
- Wine: be55b565-02d8-49f7-b038-2bdfcf4f992c
- Breast Cancer: c9ad92e7-dba1-48a6-9c92-7716f054dc8f

All 15 source-case canonical hashes matched the final report during
read-only inspection. Inspection performed no new generation or fits.
