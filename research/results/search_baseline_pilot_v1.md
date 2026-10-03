# Search baseline pilot v1

## Protocol

Random search versus mutation-only evolutionary search on scikit-learn
Iris, Wine, and Breast Cancer.

- Reserved test fraction: 20%, stratified, outer seed 42.
- Development validation fraction: 20%.
- Joint split/search seeds: 17, 23, 42.
- Reference: standard-scaled logistic regression, C=1.0,
  max_iter=5000, class_weight=null.
- Evaluation cap: eight per strategy, including the reference.
- Timeout: 30 seconds per fit; 120 seconds per search.
- Evolution: two offspring per parent, two survivors,
  ten-generation cap, no LLM client.
- Actual evaluations: 144 of 144 planned.
- Reserved test sets were not evaluated; promotion remained disabled.

The explicit unique-feature variant removed one matching-label Iris
duplicate before the outer split, retaining 149 of 150 rows.
Wine retained 178 rows and Breast Cancer retained 569 rows.
This changes empirical weighting; equal feature rows do not establish
that source entities are identical.

## Measured development results

| Dataset | Random mean best macro F1 | Evolution mean best macro F1 | Mean evolution minus random | Sample SD of delta | Evolution wins | Random wins | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|
| Iris unique features | 0.986057 | 0.972222 | -0.013834 | 0.023962 | 0 | 1 | 2 |
| Wine, no rows removed | 0.977954 | 0.977954 | 0.000000 | 0.000000 | 0 | 0 | 3 |
| Breast Cancer, no rows removed | 0.976427 | 0.972761 | -0.003666 | 0.006349 | 0 | 1 | 2 |

All nine paired runs had usable converged champions and used eight
evaluations per strategy. Random search won two runs; seven tied.
This pilot provides no observed advantage for mutation-only evolution.

## Limitations

These are selected development scores, not reserved test results.
Overlapping holdouts are dependent. Three small numeric datasets,
three joint seeds, one model family, and a small budget do not establish
statistical superiority or generalization.

LLM-guided search, mixed categorical data, other model families, and the
adaptive Supervisor were not evaluated. Future experimental changes
should be reported separately.

## Reproduction and evidence

Run:

    python -m scripts.benchmark_search_baselines --datasets iris wine breast_cancer --seeds 17 23 42 --max-evaluations 8 --total-max-evaluations 144 --duplicate-policy unique_features

Local full report:
artifacts/evaluations/benchmarks/8db97320-0816-4a46-802b-7ab638496223/summary.json

Each paired case was saved separately. Finite JSON serialization and
exact readback were checked. This checks serialization consistency,
not execution authenticity or complete code/environment provenance.
