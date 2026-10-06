# Candidate-ID selector v1

Status: standalone implementation with offline mock tests. No live-provider
experiment, search-loop integration, or performance benefit is established.

`backend.ai.candidate_selector.CandidateIDSelector(client, space, *,
pool_limit=10, random_seed=42, max_calls=2, timeout_seconds=300)` uses the
existing `LLMClient.generate` interface and validated mixed classification grid.
`select(known_pipelines, *, measured_feedback="")` builds a reproducible unseen
pool and asks the provider for exactly `pool_sha256` and `candidate_id`.
The pipeline is retrieved from the local pool; the provider cannot supply or
modify it. Membership and response validation are enforced locally even if
the provider ignores the response schema.

The result includes the complete pool snapshot, selected ID and pipeline when
accepted, call counters, prompt/response hashes, duration, and a bounded
diagnostic category. It never stores raw responses or exception messages.
Statuses are `selected`, `exhausted`, `call_budget_exhausted`, `rejected`, and
`provider_error`. Invalid caller inputs raise `ValueError` before generation.
At most one attempt occurs per `select`; rejection or provider failure consumes
one call. There is no automatic retry, fallback, or model fit.

Within an instance, accepted pipelines become additional exclusions, including
if a caller mutates a returned pipeline. The caller must still supply all
evaluated, failed, and pending pipelines for the current search context.
The object is sequential, in-memory, and not thread-safe. Recreating it resets
its call counter and local exclusions; future integration must persist a ledger
and enforce the overall budget rather than recreating objects to bypass caps.
Before execution, recheck current exclusions, atomically claim the candidate
where concurrency exists, and reserve the fit/time budget.

Feedback must be caller-curated development/validation evidence, at most 12000
UTF-8 bytes. Never supply reserved-test results, raw rows, or private records.
This text boundary does not itself verify feedback provenance or accuracy.
Responses must be text of at most 4096 UTF-8 bytes and strict JSON without
duplicate keys, nonfinite constants, markdown fences, or extra fields. A stale
pool hash or unknown ID is rejected. Hashes identify content, not authentication.
The small response bound limits parsing; the provider transport must also bound
received bytes. The timeout is forwarded to the adapter; this module cannot
enforce a hard timeout against an adapter that ignores it.

Uniform pool sampling is over configurations, not model families. Existing grid
imbalance remains. Reproducible pools/prompts do not guarantee deterministic LLM
outputs. The prompt objective is validation macro F1, matching the current study.
No claim is made for other metrics or tasks. Future selector baselines must use
identical pool snapshots and feedback, with matched budgets and recorded runtime.
Candidate presentation, selective calling, and provider changes should be tested
separately. Keep frozen study artifacts and the existing proposal path intact.

Verification: `python -m unittest discover -s tests -p 'test_candidate_selector.py' -v`.
The tests use mocks only and make no provider calls or model fits.
