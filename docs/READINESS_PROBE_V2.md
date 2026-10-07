# One-call synthetic readiness probe for discovery v2

This addition leaves existing engines, protocols and ledgers unchanged.
Preparation performs no HTTP requests or fits. It verifies an existing metadata
snapshot against current engine/collector hashes and environment, freezes the
current clean code provenance, and constructs an explicit synthetic fixture.
The reference snapshot may precede the probe's additive commit; its engine,
collector, settings and environment must still match current observations.

The fixture has synthetic numeric data, five valid warm-start configurations,
invented .5 fold scores and bounded feedback. The prompt explicitly labels these
as invented readiness data, not measured research evidence. Pool mode uses ten
unseen candidates. Proposal mode uses the full existing schema and initial
novelty exclusions. This is an initial guidance fixture, not a maximum-size
history, a dataset benchmark or a performance experiment.

The runner creates an exclusive ledger root and permanently reserves one
provider attempt with zero fit budget before spawning the worker. The default
whole-worker deadline is 360 seconds, including startup and metadata checks.
The worker reuses the orphan/deadline watchdog and parent terminate/kill cleanup.
Cleanup can add up to four seconds; OS/runtime failure can prevent timely cleanup.
Killing the local worker does not guarantee cancellation of Ollama server work.

Fresh metadata is captured before and after the generation attempt: normally
eight metadata requests total, separate from the one generation allowance.
Identity, settings, context metadata, template/system/parameter hashes, version,
environment and code must remain compatible. Each metadata phase has at most
20 seconds of the remaining deadline; generation respects its configured timeout.
A dispatch marker is written before client invocation. Failed/invalid attempts
are not retried. A timeout or worker exit retains the reservation and unknown
actual counts; it does not become a zero-call result.

A pass requires an accepted valid unseen response, consistent metadata,
provider-reported matching model name, positive token counts, output within the
requested limit, completion_reason=stop and at least 256 tokens of reported
context margin. The parent rechecks receipt/plan hashes and the pass evidence.
The label is passed_this_fixture. Provider counts do not independently rule out
silent prompt truncation. A pass is not proof of general context fit, repeatable
reliability, capability on the other mode, or better ML pipeline performance.

After installing, testing and committing, run from the repository root with
Ollama available:

    ./.venv/bin/python -m scripts.run_readiness_probe_v2

Default: pool mode and the exact metadata snapshot already captured in this
session. --snapshot accepts another explicit snapshot; --mode proposal selects
the other fixture. Each mode's fixed initial_*_v1 root refuses replacement or
repeat execution. Review failed evidence before any separately authorized new
probe version; do not delete a reservation to retry.

Results live under artifacts/evaluations/readiness_probes_v2/initial_pool_v1
(or initial_proposal_v1). The manifest freezes the fixture/reference; receipt.json
stores request/response hashes, decision, token metadata and elapsed time. Raw
provider responses are not stored. No training, model evaluation or test-set
access is performed. Offline installation does not start the live probe.
