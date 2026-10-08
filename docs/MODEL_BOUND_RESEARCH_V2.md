# Model-bound v2 research execution

This additive wrapper is opt-in. It does not change existing search engines,
readiness receipts, frozen protocols or old ledgers. Installation runs offline
checks only; it does not start a comparative study.

`load_readiness(root)` reads both existing initial pool/proposal ledgers and
links their passed receipts to completed outcomes and durable reservations.
`build_plan(X, y, readiness=bundle, variant=..., numeric_columns=...,
categorical_columns=...)` freezes that evidence, the development data,
search controls, model configuration, implementation and clean code provenance.
Preparation makes no metadata requests, generation attempts or fits.

`create_ledger(root, plans)` creates an exclusive finite ledger.
`execute_reserved(root, plan, X, y)` permanently reserves the full arm caps
before starting a spawned worker. Guided execution observes metadata before
search, immediately before and after each guidance attempt, and after search.
Matching includes model digest/name/details, Ollama version, template/system/
parameter hashes, endpoint, explicit generation settings, context metadata,
software environment, search implementation and current clean code provenance.
The client uses the frozen endpoint directly. Provider timeout must equal the
readiness reference timeout. Non-LLM arms start no provider metadata or generation
requests and retain zero provider-call caps.

The saved worker message includes semantically validated search evidence,
full metadata observations and generation audit with available response usage.
Parent validation checks message hashes, model observations, semantic result
replay, call counts and prompt/status linkage before completing an outcome.
An observed model change, failed metadata capture or deadline does not become
a completed study result. Failures/timeouts keep full reservations and unknown
actual counts; no automatic retries, refunds or overwrites occur.

For n generation attempts, a successful guided arm uses 2+2n metadata captures,
normally four endpoint requests each. These metadata requests are separate from
reserved generation attempts, but consume the same whole-arm deadline.
The original fold bounds and process cleanup rules still apply. Local worker
termination does not guarantee cancellation of generation inside Ollama.

This is observation-based binding, not an atomic server/model lock. Transient
changes between observations and dishonest server metadata cannot be ruled out.
Hashes detect inconsistent evidence; they do not authenticate a maliciously
rewritten, fully coherent ledger. Initial synthetic fixture passes do not prove
that larger study prompts fit or that LLM choices improve performance.

Use the model-bound entry points explicitly for future bound plans. Existing
`bounded_research_v2.execute_reserved` calls are unchanged and do not acquire
these checks automatically. A new study protocol must still define datasets,
held-out partitions, seeds, arm order, budgets and statistical analysis before
comparative execution. This module does not create that protocol or open a test
set. Commit tested installation before preparing plans; no GitHub push is needed.
