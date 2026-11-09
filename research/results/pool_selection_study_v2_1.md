# EvoMind v2.1 matched pool selection study

Across 15 dataset–seed cases, Qwen2.5:3B with measured feedback beat random
selection in 4 cases, tied in 10, and lost in 1. Its mean advantage was
0.00089225 in development CV macro F1. Compared with the same LLM without
feedback, it won 2 cases, tied in 12, and lost in 1.

## Study design

The study compared random selection, LLM selection without feedback, and
LLM selection with feedback. Each strategy ran on Iris, Wine, and Breast
Cancer with seeds 17, 23, 29, 31, and 37. Within each dataset–seed case,
the strategies shared the development rows, cross-validation folds, warm
starts, and candidate pool. Each arm used 30 fold fits; each LLM arm used
one model call. The outcome was the best development CV macro F1.

## Results

Differences are the first strategy's score minus the second's. Absolute
differences of at most 1e-12 count as ties. All 15 pairs were available
for each comparison.

| Comparison | Wins | Ties | Losses | Mean paired difference |
|---|---:|---:|---:|---:|
| With feedback vs. random | 4 | 10 | 1 | +0.00089225 |
| With feedback vs. without feedback | 2 | 12 | 1 | +0.00092237 |
| Without feedback vs. random | 4 | 10 | 1 | −0.00003012 |

All five Iris cases tied across all three strategies. On Wine, measured
feedback improved on the no-feedback LLM at seeds 23 and 31, reduced the
score at seed 17, and tied at seeds 29 and 37. On Breast Cancer, the two
LLM strategies tied on all five seeds. Both beat random at seed 29 and
lost to random at seed 37.

These results show that LLM selection helped in some cases under this
budget. They do not establish a consistent advantage or estimate
held-out performance. The five seeds per dataset are repeated splits,
not five independent datasets.

## Evidence

- Protocol: `research/experiments/pool_selection_protocol_v2_1.md`
- Research commit: `54b4503`
- Study directory: `artifacts/evaluations/pool_selection_v2_1_54b4503_v1`
- Plan SHA256: `06a6f0f5e01bdb6bc0a52e3209f7086262fbfb8c768e7534692b3be75da8c688`
- Ledger manifest SHA256: `e73aa008a5bd826bb9fd20ef0c158e92bae8eadd81ed5c54bd2b4dc405451e3e`
- Reconciled totals: 45 completed arms, 1,350 fold fits, 30 study model calls.
  The two readiness probe calls are excluded.
