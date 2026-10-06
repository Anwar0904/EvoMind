# Paired candidate-selection pilot harness

build_candidate_pair_plan prepares a metadata-only plan for caller-supplied
DEVELOPMENT data. It fingerprints the ordered development table and labels,
then fingerprints the actual stratified train/validation partitions generated
by the same splitting function used by evaluation workers. It captures the
search space, explicit options, provider declaration, runtime, code provenance,
arm order, and total caps. It makes no provider requests or model fits.

run_candidate_pair is an explicit LIVE execution API. Do not invoke it before
freezing the study protocol and completing provider readiness and resource
checks. The installer tests mock all training and provider operations.

Before execution it verifies the plan hash, data/partition fingerprints,
current runtime and code provenance, and clean committed implementation.
Each arm receives independent deep copies of identical development data.
Both share search settings, seeds, pool rules, fit budgets and decision caps.
The random arm makes zero provider calls and records local selection attempts.
The guided arm uses the supplied client. The provider descriptor is a caller
declaration, not independent verification of remote identity or settings.

Use an ignored output root such as
artifacts/evaluations/candidate_selection_pilot_v1/pairs.
A new directory named by the plan hash is reserved exclusively. The plan and
each completed arm record are saved, then summary.json is written after
readback as a completion marker. Failure may retain an incomplete directory
and a completed first-arm record. Existing complete OR partial directories
cannot be rerun or resumed in place. This is not a global multi-case study
ledger; a newly built plan is not automatically checked against other plans.

The summary links both arm record hashes, fit/call accounting and descriptive
best-validation macro F1 delta. Cases with no eligible winner retain null scores
and a null delta. One paired case is not statistical evidence of superiority.
Prompt/response adapter timing and full search duration are retained in arm
records. Provider token usage and monetary costs require further integration.

The plan supports either arm order; predeclare and counterbalance order across
cases to reduce ordering effects. Initial pools match under identical states;
later trajectories can diverge. Uniform configurations are not balanced model
families. Cap equality does not guarantee equal actual fit counts.

Reserved test data must remain outside this API. A data-role declaration does
not prove independence, duplicate/group isolation or time-aware splitting.
Dataset preparation and final frozen-choice test evaluation remain separate.
Do not modify or rerun the original frozen development study.
