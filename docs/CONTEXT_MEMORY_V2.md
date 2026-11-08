# Development context and measured memory for discovery v2

All six arms receive the same aggregate development profile in their research
result. Guided arms use it in prompts. The API accepts only the supplied X/y;
the caller must supply development data only. This helper cannot identify a
reserved test partition accidentally passed as development data.

The profile contains row/feature counts, class-count summaries and class balance.
An evenly spaced deterministic sample of at most 2,000 rows supplies missingness,
cardinality and numeric quantiles/magnitude for at most eight features per type.
Sample statistics are labeled; omission counts are explicit. Feature names,
category strings, class labels and row records are not sent. These aggregates
are not a formal privacy guarantee. Preprocessing still fits on training folds;
profiling neither trains a model nor performs target-based feature selection.

Measured memory retains the best eligible record per represented family, the
three global leaders, the last two ineligible evaluations, and the last three
evaluations. It deduplicates to at most 12 records. Fold-score details are capped
at eight with omission counts. Failure types/counts and convergence state are
retained; raw failure messages are replaced with a generic failure type.
This is observed evidence, not a generated explanation or another LLM role.

Without-feedback arms send an empty feedback list. Dataset profiles, schemas,
controls and the fixed memory-policy label remain identical. Novelty exclusions
still encode search history; the ablation removes explicit measured feedback,
not every possible historical signal.

The result stores the profile and policy for inspection. Limits apply to profile
and memory fields, not the complete prompt or its token count. Candidate schemas
and proposal exclusions can still exceed a small model's context capacity.
Future readiness and token-budget checks remain necessary.

Implementation hashes change. Existing frozen plans/ledgers must not be edited
or reused. This update starts no live study and does not establish an LLM benefit.
