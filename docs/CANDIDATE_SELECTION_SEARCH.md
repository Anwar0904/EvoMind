# Opt-in candidate-selection search v1

Status: experimental sequential runner, verified with mock providers and fits.
The existing population-search path and frozen study remain unchanged.

Entry point:
backend.evolution.candidate_search.run_candidate_selection_search

Required inputs: validated classification space, development X/y, client,
numeric/categorical columns, max_evaluations, max_generations, and
search_timeout_seconds. Objective is validation macro F1.

The first generation evaluates conventional candidates. Later generations use
measured compact feedback and at most one candidate-ID selection per generation.
Evaluated, failed, and pending pipelines are excluded. Admitted selections get
first fit priority. The scheduler retains a descendant fit when possible.

Fit and provider-call caps are enforced within a fresh sequential run.
Deadlines are forwarded to selectors and fit workers. Expired calls do not start;
late responses cannot authorize new fits. Adapters must honor timeouts. This
does not hard-kill a provider that ignores them, and process startup/cleanup
can exceed nominal time.

Every attempted fit must have an outcome. Failed fits consume fit budget.
Terminal selection attempts remain in history. No eligible survivor means
best_pipeline=null.

Format: candidate-selection-search/1.0. Records include configuration, space
hash, history, selection/pool snapshots, counts, stop reason, survivors, origins,
and a result hash. Selection origins have no genetic parent; mutation/crossover
retain true lineage. Provenance does not establish causal improvement.
validate_candidate_selection_result checks recorded invariants.

This format is separate from legacy search-record and study-reporting APIs.
No checkpoint resume, immutable study-record integration, or concurrent shared
claims are implemented here. Data-version, code/environment provenance, and
protocol records must be added before a live study. Only development data may
enter search; reserved-test isolation remains the caller's responsibility.

The installer runs offline tests only. No live experiment, commit, or push.
Next: persistent study records, an identical-pool random-selector control,
a frozen protocol, readiness verification, and bounded live evaluation.
