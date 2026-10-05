# Saved LLM proposal attribution v1

## Evidence and method

Read-only analysis of nine saved Qwen-guided search cases.
No new model fitting or provider calls were performed.
Every saved attribution was reconstructed against its source history.
Source benchmark identity was checked using its canonical content hash.

## Recorded participation

| Dataset | Seed | Admitted | Completed | No recorded evaluation | Winner origin | LLM ancestor roots |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| iris | 17 | 2 | 1 | 1 | initial_parent | 0 |
| iris | 23 | 1 | 1 | 0 | initial_parent | 0 |
| iris | 42 | 2 | 2 | 0 | llm | 1 |
| wine | 17 | 2 | 2 | 0 | initial_parent | 0 |
| wine | 23 | 2 | 2 | 0 | mutation | 0 |
| wine | 42 | 1 | 1 | 0 | initial_parent | 0 |
| breast_cancer | 17 | 2 | 1 | 1 | mutation | 0 |
| breast_cancer | 23 | 2 | 2 | 0 | mutation | 0 |
| breast_cancer | 42 | 2 | 2 | 0 | initial_parent | 0 |

Totals: 18 proposal attempts, 16 admitted proposals, 14 completed
proposal evaluations, zero recorded failed proposal fits, and two
admitted proposals without recorded evaluations.
No reported fit evaluations were outside the completed history.

## Interpretation

For Iris seed 42, the final winner originated as an LLM proposal.
Its macro F1 was 0.9581699346405229, tying random search and exceeding
mutation-only search's 0.9166666666666666 on that development split.

For breast cancer seed 17, the first LLM proposal completed with
macro F1 0.9649865332820315 and had two evaluated descendants.
The second proposal was admitted but had no recorded evaluation.
The final winner originated from mutation of the reference and had
no recorded LLM ancestry. Its higher arm-level score cannot therefore
be attributed directly to either LLM proposal.

Admission is not evaluation. Evaluation is not convergence.
Recorded lineage participation is not proof of a causal improvement.
First recorded introduction determines origin; later rediscovery does
not retroactively assign ancestry.

## Boundaries

The helper requires complete histories starting at generation 1.
Changed cached outcomes, inconsistent fit counts, invalid parent
identities and falsely included duplicates are rejected.
Terminal work absent from completed history is reported separately.
Missing metrics are not fabricated. Source hashes establish consistency,
not authenticated execution. Original benchmark evidence remains unchanged.

## Reproduction

Benchmark: artifacts/evaluations/multidataset_llm_ablations/9557ab4c-1f6a-43dc-9d98-e83b3da03f33/summary.json
Attribution: artifacts/evaluations/llm_attribution/42adce4b-7ae9-4983-914e-85ccbb48f64a.json

    python -m scripts.demo_llm_attribution --benchmark artifacts/evaluations/multidataset_llm_ablations/9557ab4c-1f6a-43dc-9d98-e83b3da03f33/summary.json
