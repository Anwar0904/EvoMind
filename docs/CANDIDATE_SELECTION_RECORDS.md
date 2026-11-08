# Candidate-selection research records

This opt-in record format is separate from the frozen development study and
legacy search records. It performs no generation or fitting.

Before a run, call capture_candidate_run_context with the dataset version,
actual content and partition SHA-256 hashes, protocol dictionary, and public
provider name/model/settings. It captures installed package/platform versions
and existing code provenance. Do not supply credentials or raw dataset rows.
After a run, build_candidate_search_record validates the result and stores the
complete search space and captured context. Save under a new research directory,
for example artifacts/evaluations/candidate_selection_pilot_v1/records.

Files are named by the complete record SHA-256 and created exclusively.
Saving an existing name raises FileExistsError without replacing it.
Loading checks the filename, record hash, strict JSON keys, result hash,
and the runner's history/budget/origin validation.

These hashes detect changed content; they are not signatures or proof that
caller-supplied dataset identifiers, partitions, provider settings or protocol
claims are true. Context should be captured before execution with a clean
committed implementation. This module does not independently enforce protocol
compliance, reserved-test isolation, or verify remote model identity.

A process crash during writing can leave an incomplete file; loading rejects
it. This is completed-run storage, not checkpoint/resume support, a shared
budget ledger, or a transaction for multiple workers. Token usage and monetary
cost are not yet captured by this runner. Matched random selection and the
experiment harness are subsequent work; no new research result is claimed.
