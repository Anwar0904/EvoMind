# EvoMind v2.1 held-out evaluation protocol

Does the small development CV advantage of feedback-guided search persist
when each run's recorded winning pipeline is evaluated on its reserved rows?

This follow-up uses 45 frozen arm choices from 15 dataset–seed cases. All
development fingerprints and ordered development and holdout row IDs matched
the study plan. No holdout scores were computed when the choices were frozen.

- Study code: `54b4503`
- Source plan file SHA256: `1287338a6e9e1c9196d0e545e875164487cb302f9d5f76a5d276348de1479220`
- Freeze manifest: `artifacts/evaluations/pool_selection_v2_1_holdout_followup/freeze.json`
- Freeze file SHA256: `3a632640d10b9b948e449bee867d33a9c1b3fb76b4eb2781592b18df36cd27ec`

## Evaluation rules

1. Use the source plan's ordered development and holdout row IDs for each case.
2. Use the study pipeline builder, original columns and case seed. Fit all preprocessing and the frozen pipeline on development rows only.
3. Permit one refit per arm and no new search, model calls, or substitutions.
4. Score once on that case's holdout: macro F1 over the development class labels, with zero_division=0. Preserve failures and report missing pairs.
5. Primary: with feedback minus random. Secondary: with feedback minus without feedback, and without feedback minus random.
6. Report per-case deltas, mean paired delta, pair count, and wins/ties/losses with absolute tolerance 1e-12. Report each dataset separately.
7. Treat seeds as repeated splits. No tuning on scores or independent-dataset claim.

## Interpretation

The comparison measures the final pipeline from each search strategy.
It does not isolate the direct contribution of the LLM-selected candidate.
Rows are held out within each case; the five seeds reuse observations from
the same dataset. This is a follow-up on three previously studied datasets,
not independent confirmation on new datasets.
