# Semantic validation of completed discovery v2 results

run_variant validates its result before returning. The bounded parent validates
again against the frozen plan's controls and supplied development data before
recording a completed ledger outcome. Validation performs no fits or provider
calls. Existing raw discovery.run remains a lower-level engine entry point;
use run_variant or the bounded wrapper for validated research output.

The validator checks the result hash, fixed research variant/feedback/roles,
recorded controls, normalized development fingerprint, aggregate profile,
stratified fold partition and declared search-space fingerprint. Each candidate
must have a unique canonical grid identity. Fold scores must be finite in [0,1];
eligible means and sample standard deviations must match the recorded scores.
Incomplete, failed and nonconverged evaluations have no eligible fitness.

Records now include fold_attempts and search_attempt. Charged fold attempts,
including failures/timeouts, sum to actual_fits. A final SearchDeadline marker
is not charged as a fit. Partial records are allowed only at deadline termination.
The best record, tie rule and final population are recomputed.

Warm-start RNG, evolutionary RNG, pool RNG and random-selection RNG are replayed
from the seed. Recorded offspring, operators, parents, generation and intervention
slots must match the deterministic replay using the recorded measured fitness.
Parents must be prior eligible records. This checks trace consistency; it does
not independently verify that recorded measurements were actually obtained.

Guidance prompt/schema representations are reconstructed from the development
profile, measured memory, available candidates and novelty exclusions. Request
hashes, sizes and byte limits must agree. Dispatched decisions must link in order
to the single-role call audit. Accepted candidate IDs must be available in the
replayed pool/space; rejected or skipped choices retain the evolutionary fallback.
A final accepted decision can remain unfitted when the deadline expires.

Response hashes/sizes and rejection statuses are checked for consistency. Raw
provider responses are not retained, so the validator cannot reparse them or
prove that a rejection reason describes the actual provider text. Hashes provide
integrity checks, not cryptographic authentication of training/provider activity.
Model provenance, readiness, cost accounting and independent test evaluation
remain separate work. These checks do not establish an LLM benefit.

Invalid worker output is recorded as failed with unknown actual counts. Its full
reservation remains charged and cannot be reused. Implementation fingerprints
change; do not edit/reuse old frozen plans or ledgers. Old v2 results lack the
new fields and are not accepted by this validator. Frozen v1 files are unchanged.
