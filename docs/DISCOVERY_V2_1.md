# Discovery v2.1: research execution guide

## Scope and version boundary

Discovery v2.1 is an opt-in classification research engine.
It evaluates candidate pipelines using stratified cross-validation on supplied
development data. It does not perform a final held-out evaluation or final refit.

Keep held-out data outside the search inputs.
Preprocessing and feature selection are fitted within each training fold.

The frozen v2 engine, seven-arm runner, protocols and saved pilot evidence remain
separate. Do not retarget the v2 runner to v2.1 or relabel v2 results as v2.1.

The v2.1 variant registry currently contains six arms:

| Arm | Selection mechanism | Measured feedback to LLM |
| --- | --- | --- |
| evolution | Evolutionary offspring | No LLM |
| random_selection | Random choice from a candidate pool | No LLM |
| pool_without_feedback | LLM chooses a candidate ID | No |
| pool_with_feedback | LLM chooses a candidate ID | Yes |
| proposal_without_feedback | LLM returns a pipeline configuration | No |
| proposal_with_feedback | LLM returns a pipeline configuration | Yes |

The independent pure-random implementation remains in
`backend/evaluation/pure_random_v2.py`. It is not a seventh entry in the v2.1
registry. A future v2.1 study must explicitly define and validate its baseline
integration; the existing v2 runner is not a v2.1 study runner.

## Search and fair accounting

The current search space contains 720 configurations across logistic regression,
random forest, gradient boosting, SVM and k-NN.

All six arms use one seeded warm-start configuration per family.
Evolution, pool construction and random selection use separate random streams.
Crossover uses sorted parameter names to avoid insertion-order dependence.

Selection opportunities and actual provider calls are separate counters.
A skipped, rejected or failed guidance request consumes its scheduled selection
opportunity. A request skipped before provider invocation consumes no provider
call. Invalid responses do not trigger an automatic retry.
The matched random-selection control uses the selection-opportunity budget.

Both proposal arms receive score-free exclusions for previously evaluated
configurations, including failed evaluations.
The response schema permits only unseen configurations from the finite space.
Local response validation still rejects invalid or repeated configurations if
the provider ignores the schema.

Measured feedback is supplied only to feedback-enabled arms.
The proposal schema constrains valid output; it does not guarantee useful
suggestions or improved ML performance.

## Entry points

| File | Responsibility |
| --- | --- |
| `backend/evolution/discovery_v2_1.py` | Search, CV evaluation and lineage |
| `backend/evolution/population_v2_1.py` | Population selection and offspring |
| `backend/evolution/novelty_v2_1.py` | Score-free exclusions and unseen schema |
| `backend/evolution/guidance_request_v2_1.py` | Bounded request and response validation |
| `backend/evaluation/research_variants_v2_1.py` | Six arms and isolated guidance role |
| `backend/evaluation/result_validation_v2_1.py` | Saved-result consistency and replay checks |
| `backend/evaluation/bounded_research_v2_1.py` | Reservations, environment binding and deadlines |
| `backend/evaluation/model_snapshot_v2_1.py` | Metadata-only model provenance |
| `backend/evaluation/readiness_probe_v2_1.py` | One-attempt synthetic readiness probe |
| `backend/evaluation/model_bound_research_v2_1.py` | Readiness-bound research execution |

Direct search calls do not create durable reservations.
For model-bound research, use the model-bound wrapper and its validated plans
and ledger. The current bounded provider integration supports Ollama.

## Evidence sequence

1. Finish and commit implementation changes; use a clean checkout.
2. Capture compatible model metadata with `capture_model_snapshot_v2_1`.
3. Prepare separately budgeted pool and proposal readiness fixtures.
4. Validate both saved receipts and their ledger links with `load_readiness`.
5. Freeze the study protocol and controls before using `build_plan`,
   `create_ledger` and `execute_reserved` for research execution.

Metadata capture makes metadata requests, but performs no generation or fits.
Each readiness fixture reserves at most one generation attempt and zero fits.
Fixture feedback is explicitly synthetic, not measured research evidence.

A `passed_this_fixture` receipt establishes a pass only for that fixture and
bound configuration. It does not establish general reliability, readiness for
arbitrarily large histories, or an LLM performance advantage.

A frozen plan binds data, controls, implementation and runtime environment.
Model-bound execution additionally checks compatible model evidence and code
provenance. Hashes support consistency checks; they are not digital signatures.

## Evidence compatibility and preservation

Preserve original snapshots, receipts, reservations and outcomes, including
failed attempts. Never delete an occupied slot to obtain another attempt.

Changes to fingerprinted source files can invalidate compatibility with earlier
readiness evidence. The readiness CLI is included in the source fingerprint.
Historical passes remain historical evidence; do not edit their hashes to make
them appear compatible with changed code.

The CLI uses fixed `initial_pool_v1` and `initial_proposal_v1` directories under
`artifacts/evaluations/readiness_probes_v2_1`.
Existing directories are not overwritten. A separately planned new probe version
requires a distinct evidence root through the underlying API; the current CLI
does not expose an output-root argument.

## Failure behavior

The readiness CLI exits with zero for a completed outcome and nonzero for failed,
inconclusive, unknown or missing outcome status. Unhandled errors also fail the
command. Shell automation must check the process exit status.

Reservations are retained after failure or timeout.
Unknown usage must remain unknown, rather than being reported as zero.
Do not automatically retry failed or inconclusive research execution.

Local process termination does not guarantee cancellation of server-side model
work. Request byte limits also do not guarantee that every future prompt fits
the model's token context.

## Offline checks

From an activated environment at the repository root:

    python -B -m unittest discover -s tests -p 'test_readiness_probe_cli_v2_1.py' -v
    python -B -m scripts.capture_model_snapshot_v2_1 --help
    python -B -m scripts.run_readiness_probe_v2_1 --help

The help commands do not start metadata capture, generation or fitting.
The CLI regression tests mock probe execution.

## Validation and reporting boundaries

A unittest pass does not substitute for PostgreSQL/API integration tests.
The database and health API pytest checks require a configured test database.
Record operating-system and environment coverage explicitly.

A billing-blocked CI job that never started provides no test result.
Keep required integration checks pending until they actually execute.

Development CV scores, successful readiness fixtures and passing software tests
are different forms of evidence. None alone proves an LLM advantage.
Report comparisons across the predeclared cases, preserve negative results and
ties, and distinguish descriptive pilot findings from confirmatory conclusions.
