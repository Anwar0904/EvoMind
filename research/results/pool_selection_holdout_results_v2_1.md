# EvoMind v2.1: held-out pool selection results

The feedback-guided search beat random selection in 1 of 15 matched cases, tied in 10, and lost in 4. Its mean advantage of +0.00089225 macro F1 in development CV reversed to −0.00731186 on holdout.

Each arm used its previously frozen winning pipeline, refit once on its development rows and scored once on its reserved rows. All 45 arms completed. The follow-up made no new LLM calls. The primary comparison was feedback versus random.

## Paired differences in holdout macro F1

| Scope | Comparison | Wins | Ties | Losses | Pairs | Mean difference |
|---|---|---:|---:|---:|---:|---:|
| All | Feedback − random | 1 | 10 | 4 | 15 | -0.00731186 |
| All | Feedback − no feedback | 1 | 13 | 1 | 15 | -0.00002035 |
| All | No feedback − random | 1 | 10 | 4 | 15 | -0.00729151 |
| iris | Feedback − random | 0 | 4 | 1 | 5 | -0.00668338 |
| iris | Feedback − no feedback | 0 | 5 | 0 | 5 | +0.00000000 |
| iris | No feedback − random | 0 | 4 | 1 | 5 | -0.00668338 |
| wine | Feedback − random | 1 | 3 | 1 | 5 | -0.00964564 |
| wine | Feedback − no feedback | 1 | 3 | 1 | 5 | -0.00006105 |
| wine | No feedback − random | 1 | 3 | 1 | 5 | -0.00958459 |
| breast_cancer | Feedback − random | 0 | 3 | 2 | 5 | -0.00560657 |
| breast_cancer | Feedback − no feedback | 0 | 5 | 0 | 5 | +0.00000000 |
| breast_cancer | No feedback − random | 0 | 3 | 2 | 5 | -0.00560657 |

## Results by dataset and seed

| Case | Feedback | No feedback | Random | Feedback − random | Feedback − no feedback | No feedback − random |
|---|---:|---:|---:|---:|---:|---:|
| iris-seed-17 | 0.966583 | 0.966583 | 0.966583 | +0.00000000 | +0.00000000 | +0.00000000 |
| iris-seed-23 | 1.000000 | 1.000000 | 1.000000 | +0.00000000 | +0.00000000 | +0.00000000 |
| iris-seed-29 | 0.966583 | 0.966583 | 1.000000 | -0.03341688 | +0.00000000 | -0.03341688 |
| iris-seed-31 | 0.897698 | 0.897698 | 0.897698 | +0.00000000 | +0.00000000 | +0.00000000 |
| iris-seed-37 | 0.933333 | 0.933333 | 0.933333 | +0.00000000 | +0.00000000 | +0.00000000 |
| wine-seed-17 | 1.000000 | 0.948718 | 1.000000 | +0.00000000 | +0.05128205 | -0.05128205 |
| wine-seed-23 | 0.948413 | 1.000000 | 1.000000 | -0.05158730 | -0.05158730 | +0.00000000 |
| wine-seed-29 | 0.974321 | 0.974321 | 0.974321 | +0.00000000 | +0.00000000 | +0.00000000 |
| wine-seed-31 | 0.971781 | 0.971781 | 0.971781 | +0.00000000 | +0.00000000 | +0.00000000 |
| wine-seed-37 | 0.974321 | 0.974321 | 0.970962 | +0.00335910 | +0.00000000 | +0.00335910 |
| breast_cancer-seed-17 | 1.000000 | 1.000000 | 1.000000 | +0.00000000 | +0.00000000 | +0.00000000 |
| breast_cancer-seed-23 | 0.962302 | 0.962302 | 0.962302 | +0.00000000 | +0.00000000 | +0.00000000 |
| breast_cancer-seed-29 | 0.962302 | 0.962302 | 0.980956 | -0.01865398 | +0.00000000 | -0.01865398 |
| breast_cancer-seed-31 | 0.952129 | 0.952129 | 0.952129 | +0.00000000 | +0.00000000 | +0.00000000 |
| breast_cancer-seed-37 | 0.990621 | 0.990621 | 1.000000 | -0.00937886 | +0.00000000 | -0.00937886 |

## Interpretation

Random selection had the higher mean holdout macro F1 on each of the three datasets. Giving the LLM feedback changed the holdout score in only two cases: it helped on Wine seed 17 and hurt on Wine seed 23. Across all 15 cases its mean difference from the no-feedback strategy was −0.00002035.

These comparisons evaluate the final pipeline from each search. They do not attribute the outcome to the candidate directly proposed by the LLM. The five seeds per dataset reuse observations, so these are three datasets with repeated splits, not 15 independent datasets. The findings apply to Qwen2.5:3B and the tested search budget.

## Evidence

- [Frozen holdout protocol](../experiments/pool_selection_holdout_followup_v2_1.md)
- [Development study](pool_selection_study_v2_1.md)
- [Warm-start and candidate audit](pool_selection_warm_start_analysis_v2_1.md)
- Freeze manifest SHA-256: `3a632640d10b9b948e449bee867d33a9c1b3fb76b4eb2781592b18df36cd27ec`
- Differences use full-precision scores; absolute differences at most 1e-12 count as ties.
