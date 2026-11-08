# Seven-arm execution pilot runner v2

The original development protocol is preserved. Installing a tracked runner
changes the commit, so initialization prepares a new commit-bound protocol
in artifacts/evaluations/seven_arm_execution_pilot_v2_v1.

Initialization creates separate pure-random and research ledgers with finite
plan caps. It dispatches no work and reserves no individual arm. Partial
initialization is retained and must be inspected rather than overwritten.

The CLI accepts initialize, status or run-next. run-next executes exactly
one arm in frozen cyclic order, through the existing bounded wrappers.
Failed and inconclusive outcomes remain in sequence and are not replaced.
Full underlying reservations remain charged when actual counts are unknown.

Every dispatch has an exclusive marker before the underlying execution call.
A receipt links the result to its ledger claim and outcome. A directory lock
prevents concurrent calls through this runner. Exceptions retain the lock;
an unfinished dispatch blocks continuation and is never automatically retried.
Do not delete a crash lock or dispatch marker as a routine retry procedure.

Each action validates the protocol against current clean code, datasets,
settings and readiness evidence. No held-out scoring is implemented.
Hash checks provide internal consistency, not authentication or proof of fits.
Direct calls to lower-level modules are outside the runner's ordering lock;
underlying ledgers still prevent reusing an already claimed slot.

This is exploratory development, not a confirmatory LLM advantage study.
Do not change code during execution: new commits invalidate frozen plans.
