# LLM guidance development study protocol v1

## Status and scope

Drafted before the planned matrix runs.
Execution requires completion of the readiness checks below.

This is a bounded development study on previously explored toy datasets.
It is not a preregistered external study, a final-test evaluation, or
evidence of general benefit across arbitrary datasets.

Implementation baseline: 879a9a0.
A documentation-only merge may change HEAD. Record the exact executed
commit and verify that algorithm and prompt files remain unchanged.

## Research question

Under equal maximum candidate-fit budgets, does the frozen LLM-guided
search improve selected development-validation macro F1 over mutation-only
and random search, and what additional provider cost does it incur?

Primary comparison: LLM-guided versus mutation-only.
Secondary comparison: LLM-guided versus random.

Direct LLM winners and winning LLM descendants are secondary descriptive
outcomes. Recorded ancestry establishes construction history, not causal
benefit by itself.

## Frozen experimental matrix

Datasets: iris, wine, breast_cancer.
Joint search/validation seeds: 101, 103, 107, 109, 113.
Strategies: random, mutation_only, llm_guided.

Per strategy per case: at most 16 new candidate evaluations.
Per guided case: at most two provider calls.
Total: 15 cases, 45 strategy runs, 720 candidate evaluations maximum,
and 30 provider calls maximum.

New seeds extend coverage of algorithm and validation-split variation.
They do not create independent datasets or erase prior exploration.
Confirm from saved artifacts that these cases have not already been run.
If they have, amend the seed list before inspecting their outcomes.

## Fixed data and search controls

Use the mixed classification search space with the shared reference
pipelines and forest random_state=42.
Record and verify the search-space fingerprint for every strategy.

Use duplicate-policy unique_features and record removed-row counts.
Reserve 20 percent of each prepared dataset with stratified outer split
seed 42. All search and assessment use development rows only.
Validation fraction is 0.2 with the joint seed.

Current benchmark controls:
- 30-second candidate evaluation timeout
- 600-second search timeout per strategy run
- population offspring_per_parent=2
- survivor_count=2
- max_generations=10

Use after_measured_feedback scheduling and compact feedback, including
compact_known_configurations_v1 from the frozen implementation.

Keep convergence eligibility, full-set novelty exclusions, numeric
canonicalization, cache behavior, and proposal-priority scheduling intact.
Do not retain a failed or non-converged candidate merely to favor the LLM.

Equal fit caps do not mean equal executed counts, compute, or wall time.
Report actual resource use and early stopping for every arm.

## Fixed provider controls

Provider: Ollama.
Model: qwen2.5:3b.
Generation options:
temperature=0, seed=17, num_predict=512, num_ctx=8192.
Provider-call timeout: 300 seconds.

The model generation seed remains fixed while joint search seeds vary.
Record provider-reported model identity, runtime provenance, available
model digest, generation settings, token usage, and call durations.

Do not update the model or dependencies midway through the matrix.
Missing identity or usage fields remain explicitly unavailable.
Do not infer dollar cost from missing metadata.

No automatic retries. Rejected, duplicate, malformed, failed, and timed-out
provider calls count against the call budget.

## Execution and accounting

After readiness checks, run one dataset at a time with all five seeds.
Each dataset command has caps of 240 fits and 10 provider calls.
The whole planned matrix remains capped at 720 fits and 30 calls.

Maintain a study ledger with intended cases, artifact paths, exact command,
commit, start/end times, completion status, and consumed resources.
Do not duplicate baseline runs to make favorable comparisons.
Do not rerun unfavorable cases or add seeds after inspecting results.

If execution crashes, preserve partial case artifacts and record the
failure. Any recovery must count previous consumed resources and identify
duplicate attempts; a fresh command's caps do not reset study-wide usage.
Document amendments before dependent execution.

Current strategy order is fixed: random, mutation-only, LLM-guided.
This limits interpretation of wall-time comparisons because warm-up,
caching, and machine load can affect timings.

## Outcomes and analysis

For each dataset, report all five paired score differences, their mean
and sample standard deviation, and exact wins/ties/losses.

Primary outcome: LLM-guided minus mutation-only development macro F1.
Secondary outcome: LLM-guided minus random development macro F1.
An absolute macro-F1 gain of 0.005 is a prespecified practical reference,
not a statistical-significance threshold.

Report actual fits, accepted proposals, duplicate/schema rejections,
convergence failures, provider calls, available tokens, and call time.
Report winner origin, winning LLM roots, and evaluated descendants using
the attribution validator. Do not infer ancestry from model names alone.

A missing champion is a missing score, not zero.
Retain the case in failure accounting. For each paired score summary,
show usable and excluded counts and reasons. Do not silently drop failures
or replace them with favorable reruns.

Seeds share data and are not independent population samples.
With only three datasets and five seeds, emphasize descriptive results.
Do not claim statistical significance from wins alone or pool all
15 cases as independent evidence of generalization.
Any later inferential analysis needs an explicit method and assumptions.

Acceptance improvement is not equivalent to quality improvement.
Report quality and provider overhead separately rather than hiding
latency inside fit-budget comparisons.

## Readiness checks before live execution

1. Verify a clean checkout, frozen implementation, passing required checks,
   data/grid fingerprints, and provider identity.
2. Audit expected prompt and schema size for the larger budget.
   Use the amended num_ctx=8192 setting. Recent-entry limits do not
   bound the full exclusion schema. The synthetic audit below is not
   an upper bound for every possible search history.
   Resolve context-capacity concerns before the matrix. Any setting change
   requires a protocol amendment before viewing matrix results.
3. Verify durable study accounting and recovery rules.
   Existing per-command caps alone do not enforce cumulative rerun caps.
4. Confirm no reserved-test information enters prompts or search.
5. Confirm attribution and failure summaries support all planned cases.

These checks do not authorize an untracked large run. No model calls are
performed by creating this document.

## Final evaluation and extension

The current toy benchmark reserves test rows but does not evaluate them.
CSV final evaluation accepts its own verified saved-search reports;
do not pass toy benchmark summaries to it as if they were CSV reports.

Before final-test evaluation, add and verify the appropriate integration,
freeze selection rules, and account separately for final training fits.
Never use final-test outcomes to select prompts, settings, or variants.

Additional real datasets and live models require a separately frozen
extension with identities, budgets, and data-suitability checks.
This study alone supports conclusions about Qwen2.5:3b and the specified
search space and development datasets, not all LLMs or ML tasks.

## Reporting commitment

Preserve all earlier pilot findings, including direct wins, ties,
duplicate rejections, non-convergence, and prompt overhead.
Keep exploratory pilots separate from this matrix.
A mixed or negative result is a valid outcome. Do not change the protocol
simply to obtain an LLM win.

## Context amendment v1 — 2026-10-05

Before executing the new-seed matrix, change num_ctx from 4096 to 8192.
All other matrix controls and the 720-fit / 30-generation-call caps remain
unchanged. No matrix outcomes were used to choose this amendment.

A synthetic audit intercepted requests through the existing proposal,
novelty, benchmark, and Ollama request builders. No generation or fits
occurred. Scenarios used alternating declared model families, up to
16 synthetic converged measurements with macro F1=0.5, and the following
known-configuration counts. These are size fixtures, not research scores.

| Known configurations | Prompt text tokens | Locally rendered input tokens | Headroom at 8192 after 512 output tokens |
| ---: | ---: | ---: | ---: |
| 0 | 843 | 872 | 6808 |
| 8 | 3154 | 3183 | 4497 |
| 16 | 3869 | 3898 | 3782 |
| 32 | 4110 | 4139 | 3541 |

The 32-configuration prompt alone exceeded 4096 tokens. The
16-configuration rendered input plus the planned output allowance
also exceeded that capacity.

Audit tooling used tokenizers 0.23.2 and the official
Qwen/Qwen2.5-3B-Instruct tokenizer at revision
3ca5f5bff0f44b2b436a9aba99b900ab157c9a27.
Tokenizer SHA256:
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539.
All 151665 tokenizer vocabulary entries and 151387 merge rules matched
the local model metadata. The local runtime was Ollama 0.34.3 with
qwen2.5:3b, Q4_K_M quantization, and a reported model context length
of 32768. The audit machine had 16 GiB RAM; this is provenance, not a
portable hardware requirement or a speed guarantee.

Rendered counts manually reproduced the observed generate template,
including its system text. They do not independently verify server
tokenization, absence of truncation, schema handling, or all possible
search histories. Schema byte counts were measured separately and
were not treated as prompt tokens.

Before the matrix, permit at most one separately recorded synthetic
runtime readiness generation: num_ctx=8192, num_predict=1, timeout=300
seconds, with no automatic retry and no model fits. Preserve its request
identity, runtime metadata, usage, duration, and outcome. It is outside
the matrix's 30-call cap and must be reported separately; the combined
authorized ceiling is therefore 31 generation calls. A failed or
inconclusive check blocks execution pending a documented resolution.

The one-token readiness response is not a pipeline proposal or a model
quality result. It does not establish runtime performance for full
512-token proposals. Durable matrix accounting remains a separate
readiness requirement.

Tokenizer tooling remains optional and outside the search runtime.
OpenAI and Anthropic need their own provider-specific audits when studied.

## Readiness result and accounting implementation

The single permitted synthetic readiness generation completed on code
revision 4c66d6c. Ollama reported prompt_eval_count=4139, matching the
locally rendered input count, and eval_count=1 with done_reason=length.
Elapsed client time was 161.37964921398088 seconds. No model fits occurred.
The readiness allowance is consumed; do not repeat it.

Retained receipt:
artifacts/evaluations/llm_readiness/development_protocol_v1_context.json

This verifies the audited synthetic request's reported input count at
num_ctx=8192. It does not prove a worst-case bound for every history or
establish full-proposal latency or quality.

Persistent accounting now uses three dataset batch slots, each reserving
240 fits and 10 generation calls before execution. Reservations remain
consumed after completion, failure, or interruption. Actual counts are
reported separately where known. An incomplete batch cannot automatically
resume or rerun under this implementation.

Initialize the ledger only after the accounting implementation is merged,
required checks pass, and the checkout is clean. The manifest records that
exact implementation commit and the frozen protocol, readiness, provider,
environment, dataset, partition, and grid evidence. Verify that intervening
accounting changes did not alter the frozen optimization/prompt behavior.

All matrix runs must use the same retained ledger through --study-ledger
and --study-batch. An ordinary benchmark run outside that ledger is not an
accounted run of this matrix. Do not initialize a replacement ledger to
repeat completed or unfavorable cases.

Before execution, still confirm attribution/failure reporting and the
planned-case review. This document update itself performs no matrix work.
