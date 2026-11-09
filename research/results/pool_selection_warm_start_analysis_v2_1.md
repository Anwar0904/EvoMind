# What the selected candidate contributed

This post-hoc analysis uses the 45 saved runs from the
[matched pool selection study](pool_selection_study_v2_1.md).
It compares the selected candidate’s development CV macro F1 with the
best eligible warm-start score. The original study outcome remains the
best eligible score anywhere in the run. Differences within 1e-12 are ties.

| Strategy | Above warm start | Tied | Below |
|---|---:|---:|---:|
| Random selection | 2 | 0 | 13 |
| LLM without feedback | 3 | 0 | 12 |
| LLM with feedback | 1 | 1 | 13 |

Of the 10 final-score ties between the feedback LLM and random selection,
6 ended at the shared best warm-start score. In the other 4, both runs
improved beyond the warm start and reached the same final score.

The feedback LLM’s run beat random selection on Wine seeds 23, 31, and 37
and Breast Cancer seed 29. In all four, its selected candidate scored below
the best warm start. Another evaluated candidate supplied the higher final
score. These records do not establish whether the LLM choice indirectly
influenced that outcome.

No additional fits, model calls, or held-out evaluations were performed.
