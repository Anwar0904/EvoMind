# EvoMind discovery research v2

Status: experimental opt-in implementation, not a live-study protocol.
No v1 schemas, search engines, records, or prepared manifests are modified.

## Changes addressing the three identified weaknesses

1. Model diversity: 720 configurations, equally divided among logistic regression,
   random forest, gradient boosting, RBF SVM, and k-nearest neighbours. Numeric
   imputation (mean/median), scaling (none/standard/robust), and feature selection
   (all/top 50 percent) are searched. The grid is deliberately bounded; this does
   not discover new algorithms or guarantee a benefit from LLM guidance.
2. LLM scope: `pool` selects a supplied candidate ID; `proposal` produces an entire
   configuration within the same allowed grid, including configurations outside
   the sampled pool. Both validate locally, exclude every attempted configuration,
   count rejected calls, and do not retry. `random` is the matched random selection
   control, and `evolution` uses mutation/exploration without LLM calls. This v2
   implementation uses mutation, not crossover. Five shared warm-start configurations
   cover all families; assisted/control selection slots alternate with mutation.
   The `max_calls` control also caps random selection slots; actual provider calls
   remain zero in random mode.
3. Evaluation: shared stratified CV folds; all imputers, encoders, scalers and
   supervised feature selectors fit inside each training fold. Every attempted
   fold fit counts toward the budget, including failures. A candidate is eligible
   only when all folds succeed without convergence warnings. Mean macro F1 ranks
   candidates; fold standard deviation is descriptive, not a confidence interval.

## Experimental API

`backend.evolution.discovery_v2.run(X_development, y_development, ...)` accepts
explicit numeric/categorical columns, mode, seed, folds, max_fits, max_calls,
pool_limit and provider_timeout. At least five full candidate evaluations are
required for warm starts. No test data or final-model refit is accepted/performed.
Results use `discovery-v2`, dataset/space/fold fingerprints, fit/call accounting,
per-fold scores, decisions and a result digest. They do not use the v1 validators
or reporting format. The digest detects changes, not malicious rewriting.

## Required before a live benchmark

- Integrate the existing process-level fit deadline and durable reservation ledger.
- Add strict v2 persisted-record validation, runtime identity and token accounting.
- Freeze datasets, folds, seeds, budgets and model settings in a new protocol.
- Measure prompt headroom on the chosen provider before live calls. A compact
  proposal schema helps but does not establish context safety.
- Use identical development partitions, seeds, fit caps and shared search space
  across arms. Report actual fits, failed fits, time, calls and tokens as well as F1.
- Reserve independent test data before any search. Freeze selection before final
  evaluation; CV can still be overfit through adaptive search. Consider nested CV
  when resources permit and include additional datasets for broader conclusions.

The existing frozen study remains historical evidence. Prepared v1 pilot plans
remain tied to their original commit/environment; do not run them on changed v2
code or edit their manifests. Development tests use small real fits and fake LLM
clients; these are software checks, not experimental evidence that an LLM helps.
