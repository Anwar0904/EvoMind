# V2 fold execution deadlines

Bounded plans require a positive `fit_timeout_seconds` (default 30 seconds).
Each fold runs preprocessing, fitting, prediction and macro-F1 scoring in a fresh
spawned process. Its allowance includes process startup. Whole-arm time remaining
also limits each fold and provider request. All comparison arms use these controls.

A timeout consumes one attempted-fit budget slot, yields no score for that fold,
and makes that candidate ineligible. Failed configurations are not repeated.
`actual_fits` counts charged attempts, including workers that time out during
startup; it does not count only completed training operations.

The parent terminates and joins the fold worker. A watchdog also checks its
parent and deadline. Watchdog cleanup is best effort under OS failures or code
that prevents its thread from running; it is not a sandbox for arbitrary code.
Whole-arm termination retains the existing full reservation and unknown actual
counts. Local termination does not cancel remote Ollama server generation.

Direct `discovery_v2.run` calls retain `fit_timeout_seconds=None` for compatibility;
use the bounded wrapper for research execution. Spawned entry points must run
from importable modules with an `if __name__ == '__main__'` guard.

The implementation hash changes. Existing plans/ledgers must not be edited,
rehashed, or reused. Prepare a new ledger for future experiments. This update
performs only isolated tests and does not initialize or execute a live study.

Older BOUNDED_RESEARCH_V2.md describes the previous whole-arm-only version.
Per-fold isolation adds startup overhead, which must be included in timing reports.
This change does not establish an LLM performance benefit.
