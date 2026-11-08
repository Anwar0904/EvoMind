# Metadata-only Ollama snapshots for discovery v2

The capture reuses EvoMind's existing installed-model identity parser. It makes
four metadata requests: GET /api/tags, GET /api/version, POST /api/show for the
resolved installed model name, then GET /api/tags again. No generate/chat/pull
request, training, evaluation or readiness call is performed.

Temperature, seed, num_predict and num_ctx must all be explicit. Before/after
identity/details must match. /show details must agree with the model-list entry.
The report stores the server version, model architecture, reported architectural
context length, requested context, optional capabilities, code/dependency
provenance, runtime environment and research/collector source hashes. Template,
system and parameter text are hashed rather than saved verbatim.

Unknown architectural context remains null/not_observed. A requested context
larger than the reported architectural context is rejected. A metadata match is
not evidence of effective runtime context, prompt-token fit or correct generation.
The receipt says metadata_observed and readiness_checked=false. The requested
endpoint/configuration is recorded; it does not attest the model serving a later
call. Matching digests cannot detect every transient change between observations.

Metadata responses are capped at 2 MiB, parsed with duplicate-key/nonfinite JSON
rejection, and are not retried. The metadata timeout is shared across the four
requests with remaining time passed to each socket operation and deadline checks
before/after each response. It is not a hard process-level wall-clock kill:
a slowly streaming response can overrun it before the final deadline check.
Code/environment collection occurs outside that network deadline.

The CLI requires a clean committed checkout. Installation/tests use fake HTTP
responses and temporary receipts; no Ollama process is required. After committing,
with Ollama running, capture metadata from the repository root:

    ./.venv/bin/python -m scripts.capture_model_snapshot_v2

Defaults: qwen2.5:3b, temperature=0, seed=17, num_predict=512, num_ctx=8192.
These are explicit development settings, not a final model recommendation.
CLI flags allow other models/settings. Snapshots are exclusive JSON files under
artifacts/evaluations/model_snapshots_v2, named by their snapshot hash.

No existing engine, frozen ledger or protocol is modified by this addition.
The snapshot is not yet an enforced prerequisite of bounded search; binding
readiness/provenance to a future frozen study remains separate work. This receipt
alone establishes neither LLM reliability nor improvement over baselines.

API reference: https://github.com/ollama/ollama/blob/main/docs/api.md
