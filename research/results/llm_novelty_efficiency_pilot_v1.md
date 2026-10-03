# LLM novelty and scheduling pilot v1

## Protocol and evidence

Qwen 2.5:3b was tested on 455 breast-cancer development rows.
The 114 reserved test rows were excluded from execution.
Random search, mutation-only search, and LLM-guided search each used
eight fit evaluations. The LLM arm allowed two provider calls.

Guidance variant: best_recent_failures_cache_and_generation_exclusion.

Raw evidence:
artifacts/evaluations/llm_ablations/803e240c-e5f2-4018-a1bd-64cc8745e0d7.json

## Observed result

All three strategies reached validation macro F1 0.9765221878224974.
There were 24 fit evaluations and two actual provider calls.
Both responses passed grid validation; one proposal was new and the
other repeated it. Recorded provider time was 200.41560231079347 seconds.

The preceding feedback pilot recorded 143.8966882149689 seconds.
This single comparison establishes neither a latency improvement nor
the cause of the observed time difference. No score benefit was observed.

Three further proposal attempts were rejected locally with
LLMCallBudgetExceeded. They did not make additional provider calls.

## Trace correction and subsequent engineering checks

The raw pilot incorrectly labelled the skipped duplicate as included
in LLM lineage. Its attempt status remains skipped_duplicate.
The original evidence is preserved unchanged.

The lineage classifier now respects skipped_duplicate attempt status.
A regression test checks that relationship during a real small search.

After the pilot, scheduling was changed to inspect the benchmark
client's remaining call budget before requesting another proposal.
Tests cover exhaustion before a batch and exhaustion within a batch.
This scheduling change was not exercised by the recorded Qwen pilot.

Current-generation mutation and crossover candidates are included in
proposal exclusions. Grid-exhaustion tests verify that an empty allowed
response space starts no provider call and consumes no call budget.

## Interpretation

Schema constraints do not guarantee provider compliance; Python still
rejects duplicate proposals from candidate admission.
Valid proposals, admitted candidates, and evaluated candidates are
different quantities and must be reported separately.

This pilot uses one model, dataset, and joint seed. It does not establish
statistical significance, generalization, or whether other LLMs help.
No model promotion was performed.
