# Bounded research execution v2

Experimental execution wrapper, not a frozen six-arm study protocol.

`build_plan` fingerprints development data, freezes engine controls, the variant,
declared provider settings, a whole-arm timeout and implementation file hashes.
It performs no fits or generation. Guided plans currently support Ollama only.

`create_ledger(root, plans)` creates a new StudyLedger exclusively for a finite
plan list. It refuses an existing directory. Each plan has one permanent budget
slot. `execute_reserved(root, plan, X_development, y_development)` checks data,
controls, implementation and ledger membership before reserving the complete
arm's ceilings and spawning a process. It invokes the isolated research runner.

The deadline covers the entire search arm. Startup/termination have operating
system overhead. This is not a per-fold fit timeout: skipping individual slow
candidates while continuing the search remains a separate implementation task.

Successful workers save JSON exclusively before a completed ledger outcome.
Parent validation checks the result digest, variant and resource counts.
Complete semantic record validation is still pending.

On timeout, worker failure or unverified accounting, actual counts remain null.
Full fit/call ceilings remain reserved: null means unknown, not zero. A crash
leaving a reservation without an outcome also prevents reexecution. There is no
refund, automatic retry or checkpoint resumption. Retain evidence unmodified.
Stopping the worker does not guarantee cancellation of generation already
running on the Ollama server.

Do not reuse a v1 ledger or prepared pilot directory. Use a new dedicated v2 root
only after freezing a protocol and checking provider readiness. No independent
test evaluation occurs here. Environment/model identity, token accounting,
full record validation and per-fit deadlines remain pending.

Spawned execution must run from an importable Python script or module, with an
`if __name__ == '__main__':` guard around a calling script. Do not launch it from
inline stdin Python or an unguarded notebook. Installation tests run through
`python -m unittest`; they use local fits and no real provider calls.
