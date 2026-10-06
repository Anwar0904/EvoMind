# Candidate-selection pilot protocol v1

## Purpose and status

A new development pilot comparing LLM candidate-ID selection against uniform
random selection using the same candidate-pool rules, evolutionary engine,
scheduling, novelty admission, and maximum fit/decision budgets.
This tests the revised selection mechanism. It is not a replication of the
original frozen study, a final-test evaluation, or evidence of general benefit.
Preserve the original study and its artifacts without rerunning its cases.

Preparation creates metadata only. Live execution requires a separately saved
provider-readiness receipt and an execution ledger with case/resource claims.
Neither readiness generation nor matrix execution is performed by preparation.
Record the exact clean commit and runtime in the prepared manifest. Freeze them
for the matrix; implementation or prompt changes require a new protocol version.

## Matrix and common controls

Datasets: iris, wine, breast_cancer; these have already been explored.
New joint search/validation seeds: 211, 223, 227, 229, 233.
Arms: random_selector and llm_guided.
15 paired cases, 30 strategy runs, up to 480 fits and 30 matrix provider calls.
The random arm has up to two local selection attempts and zero provider calls.
One readiness generation call is separately reserved and recorded before execution.
The total provider ceiling is 31 calls: one readiness plus 30 matrix calls.

Dataset order is iris, wine, breast_cancer; seeds use the order above.
Alternate arm order by global case index: random first on even indices,
guided first on odd indices (eight random-first, seven guided-first cases).
No favorable reruns, automatic provider retries, or replacement of failed cases.

Use unique_features preparation and record row removals; conflicting duplicate
labels fail. Reserve 20 percent by stratified outer split seed 42. Do not supply
reserved rows to search. Train/validation splitting uses development data only,
validation fraction 0.2, and the joint seed. All features are numeric in this
initial matrix. This does not establish safety for grouped or temporal data.

Shared mixed logistic-regression/random-forest grid; reference max_iter=5000,
forest random_state=42. Preserve numeric canonicalization and fixed controls.
Per arm: max_evaluations=16, max_generations=10, offspring_per_parent=2,
survivor_count=2, crossover_per_pair=0, evaluation timeout=30 seconds,
search timeout=1800 seconds, pool_limit=10, decision timeout=300 seconds.
One selection per scheduled generation after measured feedback; at most two
selection attempts per arm. Random choice seed equals the joint seed.
LLM provider generation seed remains 17.

## Provider declaration and readiness

Ollama qwen2.5:3b; temperature=0, seed=17, num_predict=512, num_ctx=8192.
Preparation records intended settings without contacting Ollama. It does not
verify installed model identity, digest, runtime, context fit, or availability.
Those require a separate readiness check using the new candidate prompt.
Do not update the model or environment during the matrix. No hosted paid calls
are part of this protocol. Provider errors/rejections consume call budgets.

## Outcomes and accounting

Primary descriptive outcome: selected best-validation macro F1 difference,
LLM-guided minus random-selector, separately for each dataset.
Report paired scores/deltas, wins/losses/ties, missing winners, actual fit counts,
selection attempts, provider calls, rejected choices, convergence, and durations.
Retain failed/incomplete cases; do not silently exclude them. Origin records
show construction history, not causal improvement. Equal ceilings do not imply
equal actual fit counts or runtime. Candidate pools can diverge after choices.

The current runner does not capture provider token usage or monetary costs.
Treat these as unavailable until explicitly instrumented; do not invent costs.
Local compute and elapsed time remain relevant. Record study-wide caps before
any live case. Existing complete or partial case directories cannot be resumed
or overwritten. The pair harness is not yet a global execution ledger.

## Interpretation limits

Five seeds on a dataset are not five independent datasets. These familiar,
small datasets are development evidence; no broad superiority or statistical
equivalence claim is supported. Uniform configuration sampling does not balance
model families because the forest grid is larger. This pilot changes the
selection mechanism and scheduling context; compare its two internal arms,
not historical scores as a causal before/after experiment.

Broader datasets, stronger providers, ablations, uncertainty analysis and
independent final-test evaluation remain subsequent research phases.
