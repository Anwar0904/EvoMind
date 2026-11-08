# EvoMind v2.1: matched pool selection on development data

Status: design for review; no runs authorized by this document alone.
Reference implementation: develop merge 47699aa. Record the full clean execution
commit separately during preparation. Preserve the frozen v2 pilot unchanged.

## Question and comparisons
Primary: does pool_with_feedback produce a better final search result than
random_selection at the same fit budget and number of selection opportunities?
Secondary: compare pool_with_feedback with pool_without_feedback to isolate the
effect of giving measured history to the selector. Also report pool_without_feedback
minus random_selection to describe selection without measured history. Only the
primary comparison is the headline. Proposal generation is outside this comparison.

## Design
Use the existing Iris, Wine and Breast Cancer loaders, in that order. For each
use seeds 17, 23, 29, 31 and 37, in that order. These are previously studied
development cases: this is exploratory, not an independent confirmation.
Use the same stratified 80:20 split per seed as the v2 preparation script;
keep holdout rows outside training, scoring, feature summaries and prompts.
Use shuffled stratified three-fold CV on the development partition with the
case seed; fit preprocessing and feature selection inside training folds.

For each of the 15 cases plan all three v2.1 arms. Starting with the order
[random_selection, pool_without_feedback, pool_with_feedback], rotate left by
the zero-based case index modulo three. Run serially, with distinct v2.1
output paths. Preserve cases even if a run fails.

## Controls and budget
All arms: identical development rows, split indices, search space, five
warm starts, population settings, search seed, pool_limit=10, cap of 30
fold-fit attempts, one scheduled selection opportunity, 30-second fold limit,
600-second arm limit. Use max_calls=1 for the selection-opportunity control in
all three arms; random_selection must make zero provider calls. Both pool
arms use the same local model, generation settings and request limit.
Bind Qwen2.5:3b to its verified snapshot and digest; no model substitution.
Use current v2.1 engine defaults for remaining controls and serialize their
resolved values before starting. Report actual resource use independently
of ceilings. A skipped or failed selection consumes its opportunity.
Ceiling: 45 arm runs, 1350 fold-fit attempts and 30 research generation
attempts. Account separately for readiness probes. No automatic retries.

Verify paired development fingerprints, folds, warm starts and the ordered
pool offered at the first intervention. Pool construction must not use a
different rule for the random arm. Later search paths may legitimately diverge.
If matching cannot be verified, report the affected pair as unverified.

## Outcome and reporting
For each run take the best eligible candidate's mean development-fold macro F1.
For each complete, verified pair subtract the control score from the first arm's
score using stored precision. Positive favors the first arm. Classify differences
within 1e-12 of zero as ties. Show all 15 case rows, per-dataset mean paired
differences and win/tie/loss counts. Overall descriptive summary: equal-weight
mean of the three dataset means; show denominators and do not report the overall
mean if any dataset has no eligible pairs. No scores imputed for missing runs.
List failed, partial, timed-out and unverified cases with reasons and resource use;
exclude noncompleted arms from score comparisons and disclose exclusions.
Seeds within a dataset are repeated measurements, not independent datasets.
Make no significance, held-out generalization, or direct winner-attribution claim.

## Before execution
A v2.1-specific preparation step must check the clean source and model identity,
compatible readiness receipts, runtime environment, split and candidate evidence,
order, resolved controls and aggregate caps. Its output is an immutable plan
in a new location; preparation itself must start no fits or generation requests.
Do not repoint the v2 runner or reuse its output directory. Review and freeze the
plan before research execution. Record any protocol change as a versioned amendment.
