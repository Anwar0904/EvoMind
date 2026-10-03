# Multidataset LLM search ablation pilot v1

## Protocol

Three datasets, three joint seeds (17, 23, 42), and three strategies:
random search, mutation-only search, and LLM-guided evolutionary search.
Each strategy allowed eight fit evaluations per case.
Qwen 2.5:3b allowed two provider calls per case, each capped at 300 seconds.
The logistic-regression reference used max_iter=5000.
The recorded unique_features preparation policy removed one Iris row;
wine and breast cancer retained all rows. Preparation preceded the
fixed outer reservation. Reserved test rows were excluded from search.

## Measured validation scores

| Dataset | Joint seed | Random | Mutation-only | LLM-guided |
| --- | ---: | ---: | ---: | ---: |
| iris | 17 | 1.00000000 | 1.00000000 | 1.00000000 |
| iris | 23 | 1.00000000 | 1.00000000 | 1.00000000 |
| iris | 42 | 0.95816993 | 0.91666667 | 0.95816993 |
| wine | 17 | 0.96796339 | 0.96796339 | 0.96796339 |
| wine | 23 | 0.96589940 | 0.96589940 | 0.96589940 |
| wine | 42 | 1.00000000 | 1.00000000 | 1.00000000 |
| breast_cancer | 17 | 0.96456846 | 0.95357143 | 0.97622780 |
| breast_cancer | 23 | 0.98818949 | 0.98818949 | 0.98818949 |
| breast_cancer | 42 | 0.97652219 | 0.97652219 | 0.97652219 |

## Paired comparisons

| Dataset | Baseline | LLM wins | Baseline wins | Ties | Mean F1 delta |
| --- | --- | ---: | ---: | ---: | ---: |
| iris | random | 0 | 0 | 3 | 0.00000000 |
| iris | mutation_only | 1 | 0 | 2 | 0.01383442 |
| wine | random | 0 | 0 | 3 | 0.00000000 |
| wine | mutation_only | 0 | 0 | 3 | 0.00000000 |
| breast_cancer | random | 1 | 0 | 2 | 0.00388644 |
| breast_cancer | mutation_only | 1 | 0 | 2 | 0.00755212 |

## Cost and winning-pipeline provenance

Actual fit evaluations: 216. Actual provider calls: 18.
Total recorded provider time: 1314.895059 seconds.

The LLM-guided arm beat random search once and tied eight times.
It beat mutation-only twice and tied seven times.

For breast cancer seed 17, the winning pipeline used standard scaling,
C=0.1, class_weight=None and max_iter=5000. Its included lineage event
was a mutation of the reference pipeline at generation seed 19.
Neither of the two LLM proposals matched this winner.
Provider time for that case was 147.475733 seconds.

The observed arm-level advantage does not establish that an LLM-proposed
pipeline caused the gain. Proposal insertion can change the search
trajectory and allocation of the fit budget; causal attribution remains
unresolved. Equal fit caps do not imply equal runtime or compute cost.

## Limits and evidence

Three overlapping development splits do not establish significance or
generalization. Joint seeds change both splitting and search randomness.
LLM decoding variability is not isolated, and this benchmark evaluates
one provider model in a restricted logistic-regression grid.
It is not an evaluation of the complete adaptive Supervisor.
No reserved test evaluation or model promotion was performed.

Raw evidence: artifacts/evaluations/multidataset_llm_ablations/9557ab4c-1f6a-43dc-9d98-e83b3da03f33/summary.json

## Reproduction

    python -m scripts.benchmark_llm_search_ablation --datasets iris wine breast_cancer --seeds 17 23 42 --max-evaluations 8 --total-max-evaluations 216 --max-llm-calls 2 --total-max-llm-calls 18 --model qwen2.5:3b --timeout 300 --duplicate-policy unique_features
