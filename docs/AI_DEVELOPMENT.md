# EvoMind AI Development

## Current Web/System Status

Day 11's classification evolution workflow is complete through persistence,
research adapter, worker/retry/resume, authenticated APIs, and browser-verified
progress and best-validation-pipeline UI. The research engine remains independently
executable. Day 12 adds read-only agent and research observability. Day 13 adds
verified model registry persistence, service, API, and UI. Product LLM-guided
search, inline final evaluation, and deployment remain outside these milestones.
Day 14 now adds read-only project reporting, the operational dashboard, and JSON
export. Day 14E closure verification has passed; the implementation and
documentation form the Day 14 checkpoint.

The earlier foundation snapshot and research milestones below retain their
historical context; their test counts are not current full-suite totals.

## Historical Foundation Snapshot (Milestone 0)

Milestone 0 — Foundation: in progress.

Working branch: feature/ai-foundation.

Verified local environment:
- Intel Mac.
- Python 3.13.5.
- pandas 3.0.6.
- scikit-learn 1.9.1.

Implemented:
- Experiment request schema and validation.
- Configurable resource-request ceilings.
- Initial classification pipeline schema and validation.
- Preprocessing and logistic-regression pipeline builder.
- Training-data validation.
- Validated training and prediction entry points.
- Reproducible stratified training/validation split.
- Accuracy and macro F1 evaluation.
- Local end-to-end classification demonstration.

Latest verified test suite on macOS: 119 tests passed.

Not yet implemented:
- Persistent experiment tracking and model storage.
- Runtime resource enforcement.
- Platform integration.
- LLM agents, experiment memory, and evolutionary search.
- Final research evaluation.

## Environment Setup

Run commands from the EvoMind repository root.

Create the environment:
```bash
python3 -m venv .venv
```

Activate on macOS or Linux:
```bash
source .venv/bin/activate
```

Activate on Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```

Install recorded dependencies:
```bash
python -m pip install -r requirements-ai.txt
python -m pip check
```

Each developer creates their own environment.
The .venv directory is excluded from Git.

requirements-ai.txt records installed package versions.
Cross-platform installation has not yet been verified.

## Run Tests

```bash
python -m unittest discover -s tests -v
```

Expected: 119 tests pass.

Test groups:
- Experiment request validation: 6.
- Resource policies: 6.
- Pipeline configuration validation: 10.
- Pipeline builder: 8.
- Classification input validation: 15.
- Feature validation: 12.
- Training entry point: 7.
- Prediction entry point: 8.
- Stratified splitting: 10.
- Classification metrics: 10.
- Local experiment storage: 9.
- Experiment result validation: 14.
- Code provenance: 4.

## Experiment Request Validation

Files:
- contracts/experiment-request.v1.schema.json
- contracts/examples/experiment-request.v1.json
- backend/core/validation.py

validate_experiment_request(payload) checks required fields,
types, UUID formats, allowed values, and unexpected fields.

It returns structured errors.
An empty list means the request matches the schema.

Example UUIDs are synthetic.
Schema validation does not verify database records or ownership.

## Resource Policy

File: backend/core/policy.py

ResourcePolicy holds configurable development ceilings:
- Runtime: 300 seconds.
- Memory: 1024 MB.
- CPU threads: 2.

validate_experiment_submission(payload, policy) checks:
1. Experiment request schema.
2. Requested resources against the policy.

Policy values must be positive integers.
Booleans are rejected as policy integers.

These are request checks, not runtime enforcement.
They do not reserve memory or stop a running training process.

## Pipeline Configuration

Files:
- contracts/pipeline.v1.schema.json
- contracts/examples/pipeline.v1.json
- backend/ml/validation.py

Initial supported pipeline:
- Tabular classification.
- Numeric median imputation.
- Optional standard scaling.
- Categorical most-frequent imputation.
- One-hot encoding with unknown categories ignored.
- Logistic regression.

Configurable model parameters:
- C.
- max_iter.
- class_weight.

validate_pipeline(payload) checks schema constraints and rejects
non-finite numbers such as NaN and infinity.

Other models, feature transformations, and regression remain
planned extensions.

## Pipeline Builder

File: backend/ml/builder.py

build_pipeline() accepts:
- Pipeline specification.
- Numeric feature-column list.
- Categorical feature-column list.

It returns an unfitted scikit-learn Pipeline.

The builder combines:
1. Numeric preprocessing.
2. Categorical preprocessing.
3. Logistic regression with the lbfgs solver.

Unselected columns are dropped.
Feature selections must be nonempty overall and contain no duplicates.

The builder does not automatically detect feature types.

ColumnTransformer uses n_jobs=1.
This is not a process-wide CPU-thread limit.

## Training Input Validation

File: backend/ml/data_validation.py

validate_classification_inputs(X, y) checks:
- X is a DataFrame and y is a Series.
- Row counts and indexes match.
- Row indexes and feature-column names are unique.
- Column names are nonempty strings.
- Target labels are present and valid for classification.
- At least two target classes exist.
- The named target column is not included in X.

The target-name check does not detect every form of leakage.

validate_feature_columns() checks:
- Selected columns exist.
- Each feature is selected only once.
- Numeric features contain supported finite real numbers.
- Categorical features contain text values.
- Selected training columns are not entirely missing.

Missing feature cells are allowed.
Missing target labels are rejected.

## Validated Training

File: backend/ml/training.py

Use train_classification_pipeline() to:
1. Validate feature-table and target consistency.
2. Validate selected features.
3. Build the pipeline.
4. Normalize a copy of selected training features.
5. Fit the pipeline.

Caller data remains unchanged.

TrainingInputError exposes structured errors through its errors attribute.
Invalid pipeline configurations are rejected by the builder with ValueError.

Entirely missing selected training columns are rejected before fitting.
The lower-level imputers otherwise have dropping behavior configured.

Preprocessing statistics are learned only during fitting.
Always split the data before calling this training function.

## Validated Prediction

File: backend/ml/prediction.py

predict_classification_pipeline(pipeline, X_new):
1. Requires a fitted EvoMind pipeline.
2. Recovers feature selections from its preprocessor.
3. Checks new feature values.
4. Normalizes a copy.
5. Predicts without refitting.

Returned fields:
- classes: probability-column order.
- predictions: predicted class for each input row.
- probabilities: probability vector for each input row.

Output rows follow input order.
Input index labels are not included in the returned dictionary.

Entirely missing prediction columns are allowed because imputation
values were learned during training.

Missing required columns are rejected.
Unseen text categories are handled by the fitted encoder.

PredictionInputError exposes structured input errors.
An unfitted pipeline raises scikit-learn's NotFittedError.

## Stratified Splitting

File: backend/evaluation/splitting.py

split_classification_data() creates training and validation partitions.

Defaults:
- Validation fraction: 0.2.
- Random seed: 42.

It checks partition sizes and class representation.
It preserves feature-label alignment and returns disjoint partitions.

The same ordered data, settings, and compatible software environment
are required to reproduce the split.

This method is intended for independent rows.
Grouped or time-ordered data requires a different evaluation protocol.

The validation partition is not a reserved final test set.

## Classification Metrics

File: backend/evaluation/metrics.py

evaluate_classification(y_true, y_pred) calculates:
- Accuracy.
- Macro F1.

Both inputs must be aligned pandas Series.

The current evaluator requires at least two true classes.
It permits predictions containing only one class.
It rejects predicted labels absent from the validation target.

Macro F1 gives each observed true class equal weight.
Undefined per-class F1 values use zero.

## Local Evaluation Demo

File: scripts/demo_classification.py

Run:
```bash
python -m scripts.demo_classification
```

Flow:
1. Load the built-in scikit-learn breast cancer sample.
2. Create an 80/20 stratified split with seed 42.
3. Fit preprocessing and logistic regression on training rows.
4. Predict held-out validation rows.
5. Compute accuracy and macro F1.

Observed local output:
- Training rows: 455.
- Validation rows: 114.
- Accuracy, rounded: 0.9825.
- Macro F1, rounded: 0.9812.

This demonstrates the local ML workflow.
It is not a comparative EvoMind research benchmark or final
untouched test-set evaluation.

The demo saves local JSON records containing configuration, split row IDs, dataset fingerprint, metrics, and package versions. The fitted model is not saved.

## Code Provenance

Files: backend/experiments/provenance.py and tests/test_provenance.py

The local demo records the Git commit, whether tracked or untracked
changes exist, and the SHA-256 hash of requirements-ai.txt.
When Git metadata is unavailable, it records null values instead of
inventing a commit. Four provenance tests cover these behaviors.

A dirty-tree flag does not preserve the changed source code. The
requirements hash does not prove that installed packages match the file.
The demo records installed package versions separately.

## Git Workflow

- Develop on feature branches.
- Run relevant tests before committing implementation changes.
- Commit related code, tests, contracts, and documentation together.
- Push changes to the working branch.
- Feature-branch changes are not automatically merged into main.
- Never commit secrets, local datasets, or generated model artifacts.

## Next Work

1. Persist experiment configurations, split identities, and measured results.
2. Add experiment lifecycle handling and controlled execution.
3. Integrate with the platform through shared contracts.
4. Complete remaining foundation requirements.

Milestone 0 remains in progress.

## Local Experiment Storage

Implementation: backend/experiments/storage.py
Tests: tests/test_experiment_storage.py

Nine storage tests passed. Records are stored in artifacts/experiments/.
Existing records cannot be overwritten through the store.
Publishing uses hard links and requires filesystem support.
Generated records are ignored by Git and are not backed up by git push.
This is local demo storage; full experiment tracking and PostgreSQL integration remain pending.

## LLM Pipeline Proposals

- `backend/ai/interfaces.py` defines the provider interface.
- `backend/ai/ollama.py` calls a local Ollama model; the model name is configurable.
- `backend/ai/proposals.py` asks for a pipeline JSON object using the existing
  `contracts/pipeline.v1.schema.json`, then validates the returned object.
- Invalid JSON and configurations outside the pipeline schema are rejected.
- Local development was checked with `qwen2.5:3b`; it is not the chosen
  production model.
- A valid proposal is only a candidate. Resource checks and a controlled
  experiment are still required before it can be evaluated.

## Local Candidate Comparison

`backend/experiments/runner.py` evaluates a schema-valid classification
pipeline on a supplied holdout split. Its comparison function creates one
stratified split and evaluates the baseline and candidate on those same rows.

In the built-in breast cancer development dataset, changing logistic
regression C from 1.0 to 0.1 reduced validation macro F1 from about 0.9812
to 0.9716 with seed 42 and a 0.2 validation fraction. This is a development
check, not a final research benchmark.

The comparison currently returns metrics in memory. It does not yet save a
versioned experiment result or enforce runtime resource limits.

## Completed Experiment Results

`backend/experiments/results.py` builds a completed terminal result from a
valid experiment request and measured classification metrics. It validates
the result contract before saving it with `LocalExperimentStore`, which
refuses to overwrite an existing experiment ID.

The result helper alone does not resolve referenced inputs. The local runner
uses the resolver interface to check dataset, pipeline, and evaluation
version IDs before training. It saves completed and failed terminal results.
Hard runtime resource enforcement remains to be built.

## Local Request Runner

`backend/experiments/resolution.py` defines the AI-side resolver interface.
The platform can supply a storage-backed implementation without changing
the training code.

`run_local_classification_request()` checks the request against the resource
policy, resolves and verifies version IDs, trains on a stratified split, and
saves a completed or failed result through `LocalExperimentStore`.

The local runner evaluates in a spawned child process and terminates that
process when its execution deadline expires. The measured deadline begins
after process startup; input resolution and startup are not covered by a
strict end-to-end deadline. Requested memory and CPU limits are checked
against policy ceilings but are not enforced on the running process.
The process approach is intended to be portable; it has been tested on
macOS so far. Deployment-platform tests and resource isolation remain.

## Single Evolution Round

`backend/ai/search.py` connects an LLM proposal, two timed classification
evaluations, and the selection rule in `backend/ai/evolution.py`. Both
pipelines use the same dataset, validation fraction, and random seed.
A candidate advances only when its validation macro F1 is higher.

Run `python -m scripts.demo_evolution` for a local Ollama demonstration.
With `qwen2.5:3b` and the built-in breast cancer dataset, a proposed
change from C=1.0 to C=0.1 scored about 0.9716 macro F1 versus 0.9812
for the current pipeline, so the candidate was rejected.

This is one development round, not a complete evolutionary search.
Repeated selection on one holdout can overfit it. A separate untouched
test set is required for final evaluation. The demo returns its decision
in memory and does not save a versioned experiment record.

## Bounded Evolution Search

`run_evolution_search` repeats the proposal, evaluation, and selection
round up to the requested `max_rounds`. An accepted candidate becomes
the starting pipeline for the next round. Search history records each
proposal and decision. Later prompts include recent proposals and their
macro F1 gains.

An identical pipeline proposed again is recorded as `skipped_duplicate`
without another training evaluation. Run
`python -m scripts.demo_evolution_search` for a two-round local demo.

This remains a development search on one validation split. Final
performance requires a separate untouched test set. The search does
not yet save versioned records or enforce a total search time budget.

## Population Generation and Survivor Selection

`backend/evolution/mutation.py` generates distinct children by changing
one parent setting: C, numeric scaler, or class weighting. C currently
uses the development choices 0.01, 0.1, 1.0, 10.0, and 100.0.
Generation is seeded and does not modify the parent.

`evaluate_population` measures unique pipelines using identical split
settings and a timeout per pipeline. It ranks successful evaluations
by macro F1 and records failed evaluations separately.

The worker's diagnostic API returns metrics, a convergence flag, and
bounded warning details. The convergence flag means no scikit-learn
ConvergenceWarning was emitted. Population records retain warnings.

`select_survivors` selects up to the requested number of converged
candidates by macro F1. It raises an error if no candidates qualify.
Run `python -m scripts.demo_population` to evaluate one parent and
four offspring, then select two survivors.

These results remain in memory. A population generation loop,
crossover, persisted lineage, a total search budget, and evaluation
on an untouched test set remain to be implemented.

## Population Search Loop

`build_next_population` retains selected parents and generates distinct
mutations from each. `run_population_search` repeats generation,
evaluation, and survivor selection up to `max_generations`.

Mutation seeds change between generations while evaluation split
settings stay fixed. An invocation-local cache reuses successful and
failed evaluations of identical configurations. The cache is not shared
between datasets or search invocations.

Generation history records new evaluation counts, population results,
and selected survivors. Run `python -m scripts.demo_population_search`
for a two-generation development demonstration.

This loop supports mutation offspring and optional LLM proposals.
Crossover, persistent lineage, a total search budget, and final
untouched-test evaluation remain future work.

## Hybrid LLM Population Search

An optional LLM client adds one schema-validated proposal per parent
to each generation's mutation population. Later proposals receive
recent evaluation scores and convergence flags as feedback.

Proposal failures and duplicates are recorded in generation history.
Distinct LLM and mutation candidates share the same evaluator,
evaluation cache, and convergence-based survivor policy.

Run `python -m scripts.demo_hybrid_search` for a one-generation local
Ollama demonstration. The production LLM has not been selected.
Search histories currently remain in memory.

## Crossover Offspring

`generate_crossover` combines numeric scaler, C, max_iter, and
class_weight settings from two valid parent pipelines. It returns up
to the requested number of distinct children, excluding the parents.

Population generation and search accept `crossover_per_pair`.
The default is 0; a positive value enables crossover for each parent
pair. Crossover, mutation, and LLM candidates share duplicate detection,
evaluation caching, and convergence-based survivor selection.

Identical parents, or parents differing in only one supported setting,
produce no new crossover children. Crossover does not guarantee better
performance; children must be evaluated before selection.

## Search Evaluation Budget

`run_population_search` accepts `max_evaluations`, a positive integer
limiting new candidate evaluations across all generations. The default
None leaves evaluation count bounded by the generation settings.

Failed evaluations consume budget. Cached results do not consume it
again. When a population exceeds the remaining budget, candidates are
evaluated in population order up to the limit.

Results include `total_evaluations` and `stop_reason`, either
`max_evaluations` or `max_generations`. Selection uses only evaluated,
converged candidates. If none are eligible, search raises an error.

This limits evaluation count, not total elapsed time or computing cost.

## Shared Search Time Budget

`run_population_search` accepts `search_timeout_seconds`, a positive
finite number. The default None disables the shared time deadline.

The search passes one deadline to LLM offspring generation and population
evaluation. New work stops when time expires. Each training worker receives
the smaller of its normal timeout and the remaining search time. Ollama
requests similarly use the smaller configured or per-request timeout.

Only started candidate evaluations consume the evaluation budget.
Results include duration_seconds and stop_reason; search_timeout indicates
that the time budget expired. An available eligible winner is returned.
If no eligible result exists before expiry, search raises TimeoutError.

This is a cooperative deadline, not a hard infrastructure limit. HTTP
timeouts and worker cleanup can cause overrun. Disconnecting an Ollama
request does not guarantee cancellation of server-side generation.
LLM adapters used with timed search must support per-request timeouts.

## Persistent Search Records

`build_search_record` wraps a returned search result in the versioned
`contracts/search-result.v1.schema.json` format. Records contain search
identity, creation time, input version labels, configuration, generation
history, survivors, evaluation totals, stop reason, and duration.

Validation checks structure, finite JSON values, UUID and timestamp,
sequential generations, evaluation totals, converged survivors, and
consistency of the final winner.

`save_search_record` validates before using `LocalSearchStore`, which
publishes complete JSON files without overwriting an existing search ID.
Run `python -m scripts.demo_saved_search` to save and read back a real
development search under artifacts/searches.

These are snapshots saved after a search returns. Incremental checkpoints,
recovery, exact offspring lineage, verified input fingerprints, and records
for searches that raise before returning remain future work.

## Reserved Test-Set Evaluation

`reserve_classification_test_set` reserves a stratified test partition
before search. Only development rows are passed to population search,
which makes its own training/validation split within that partition.

`evaluate_final_classification` refits the selected pipeline on all
development rows, then reports metrics on reserved test rows. It rejects
overlapping row identifiers and returns convergence diagnostics.

Run `python -m scripts.demo_final_evaluation` to demonstrate the workflow.
The demo saves the search before final scoring and prints separate
validation and test metrics. Test metrics must not guide further selection.

This protocol assumes independent rows with stable identifiers. Grouped
and temporal datasets need dedicated protocols. Previous use of the demo
dataset means its scores are development checks, not a fresh benchmark.

Final scoring currently runs locally without the search worker's timeout.
Final reports can be saved using the linked-record helpers described below.
Trained model export remains future work.

## Linked Final Evaluation Records

`build_final_evaluation_record` creates a versioned report containing
test metrics, row counts, convergence diagnostics, the selected pipeline,
and a link to its source search.

Validation checks the search ID, dataset label, selected pipeline, and
SHA-256 of the canonical source search record.
`save_final_evaluation_record` verifies against the persisted search before
publishing one immutable final report per search ID in the chosen store.

The final-evaluation demo saves reports under artifacts/final_evaluations
and verifies read-back. Source-record hashes do not fingerprint datasets
or prove that test data was never used in prior decisions.

## Dataset Fingerprints

`backend/ml/fingerprints.py` computes a versioned SHA-256 fingerprint
for supported classification data. It includes feature values, targets,
row order and identifiers, column names, and supported dtype metadata.
Unsupported scalar types are rejected.

The final-evaluation demo records development and test fingerprints in
the search configuration before search begins.
`evaluate_verified_final_classification` checks both partitions against
those fingerprints before evaluating the recorded winning pipeline.
Changed data or missing fingerprints are rejected before final training.

Verification: 284 tests passed locally, GitHub Actions passed on Linux
and Windows, and the real demo saved and read back its linked reports.

Fingerprints detect changes relative to the recorded data. They do not
prove that test data was never used in earlier decisions. Existing search
records remain readable, but verified evaluation requires fingerprints.

## Fitted Model Artifacts

`LocalModelStore` saves a fitted scikit-learn pipeline in an immutable
UUID-named ZIP artifact containing pipeline.joblib and manifest.json.
The manifest records Python and dependency versions and a payload checksum.
Existing model IDs cannot be overwritten.

`inspect` verifies the checksum and reads metadata without deserializing
the model. `load_trusted` checks the recorded environment before loading.
Only artifacts from trusted training sources may be loaded: a checksum
detects corruption but does not authenticate the artifact's creator.

`evaluate_final_classification_with_model` returns the report and the
exact fitted pipeline used for final scoring. Its fingerprint-verified
counterpart checks the recorded data before fitting. Existing report-only
evaluation functions remain available.

Run `python -m scripts.demo_model_artifact` to save and reload the final
model and check identical predictions and probabilities. The demo uses
the search ID as its model ID. A validated metadata link to the final
report and production model serving remain future work.

## Model Provenance Links

`backend/models/records.py` builds schema-validated links between a saved
model artifact, search record, and final-evaluation report. Links record
their IDs and hashes of the model payload, manifest, search, and report.

Validation reuses the final-report-to-search checks and verifies the model
checksum without deserializing it. Changed sources or mismatched hashes
are rejected. Links are immutable, with one saved link per search.

Run `python -m scripts.demo_linked_model` to export the exact final-scoring
model, save its link, verify read-back, and compare reloaded predictions.
Links are stored under artifacts/model_links.

These checks establish consistency with the recorded association, not
independent proof of training history or creator authenticity. Trusted
export remains responsible for associating the correct model and report.
The artifacts and link are saved separately, so interrupted exports can
leave partial outputs. Production serving remains future work.

## Verified Saved-Model Prediction

`backend/models/prediction.py` provides `predict_verified_classification`.
It accepts a search ID, a DataFrame of prediction inputs, and the link,
model, search, and final-report stores.

The helper validates the saved model link and its sources, then loads the
trusted artifact while enforcing the linked manifest hash. This check
applies to the same artifact bytes used for deserialization. Existing
prediction validation handles the new feature inputs.

The response includes search_id, model_id, pipeline_sha256, and result.
The result retains the existing prediction function's output format.
Prediction does not retrain the model.

Run `python -m scripts.demo_verified_prediction SEARCH_ID` using an
existing linked breast-cancer demo model. This is an integration check,
not a new performance benchmark.

This is an AI function for backend integration. HTTP endpoints, access
control, request limits, and production serving remain separate work.
Model files must come from trusted storage; hash checks do not authenticate
their creator. The helper currently loads the model on each call.

## Offspring Lineage

New population-search histories include `candidate_pipelines` and
`lineage` for each recorded generation. Lineage identifies retained
parents, mutation children, crossover children, and valid LLM proposals.

Events contain configuration hashes, parent indices, exact setting
changes relative to each parent, and mutation/crossover seeds.
Duplicate origins remain recorded while candidate configurations
are deduplicated. Failed LLM calls remain in `llm_attempts`.

Candidate configurations include generated pipelines that an evaluation
budget or deadline prevented training. An included lineage event means
the configuration entered the population, not that it was evaluated
or selected as a survivor.

Saved-record validation checks event identities, parent references,
setting changes, duplicate status, and candidate coverage. Older records
without lineage remain readable; their ancestry is not reconstructed.

Configuration hashes identify specifications, not fitted models.
Recorded ancestry does not independently prove execution or make LLM
generation reproducible. Incremental recovery remains future work.

## Generation Checkpoints

`run_population_search` accepts an optional `on_checkpoint` callback.
After a generation completes evaluation and survivor selection, the
callback receives an independent copy of completed history, successful
and failed evaluation caches, survivors, next parents, counts, and
elapsed duration. Callback errors propagate and stop the search.

`build_search_checkpoint` validates this state and adds versioned
identity, timestamps, dataset/protocol labels, and configuration.
Validation checks lineage, history continuity, cache consistency,
evaluation counts, and next parents.

`LocalCheckpointStore` saves immutable files under
artifacts/checkpoints/<search_id>/generation-<number>.json.
A staged complete file is published without replacing an existing
generation. Loading validates contents and path identity.
`latest` selects the highest saved generation and raises if that
checkpoint is invalid rather than silently selecting an older one.

Run:
- python -m scripts.demo_checkpoint_search
- python -m scripts.demo_checkpoint_search --interrupt-after-first

Checkpoints preserve completed generation progress. They do not yet
resume execution automatically or preserve work within an unfinished
generation. No checkpoint exists before the first eligible generation
completes. Configuration and dataset metadata must be supplied by the
caller; checkpoint validation does not independently verify live inputs.

## Verified Checkpoint Resume

`run_population_search` accepts `resume_checkpoint` for mutation and
crossover searches. Resume validates the checkpoint, development-data
fingerprint, initial parents, and matching search settings before work
starts.

It restores completed history, survivors, successful and failed evaluation
caches, and cumulative evaluation counts. Completed evaluations are not
repeated. Generation numbering continues from the saved checkpoint.

Evaluation and generation budgets remain unchanged. Recorded active
elapsed time carries forward; time spent stopped is excluded. An already
exhausted budget returns the saved winner without starting another generation.

Run `python -m scripts.demo_resume_search SEARCH_ID` to resume a checkpoint
created by the breast-cancer checkpoint demo.

LLM search resume is not supported yet. Work within an unfinished generation
is not preserved. Resume does not verify code or dependency compatibility;
use the same implementation and environment. The deadline remains cooperative.

## Checkpoint Resume Environment Checks

New search checkpoints record Python and selected dependency versions,
Python implementation, operating system, and CPU architecture at search
startup. Resume requires these details to match the current runtime before
data fingerprinting or new search work begins.

Older checkpoints without environment details remain readable, but cannot
resume under this guard. Start a new search rather than adding current
environment details to an old checkpoint.

This check does not verify source-code compatibility, native-library builds,
thread settings, or hardware equivalence. Matching recorded details does
not guarantee identical numerical results. Use the same implementation
when resuming. LLM search resume remains unsupported.

## Dataset Quality Analysis

`backend.data.quality.checks.analyze_quality` reports missing counts and
percentages for each column, duplicate rows beyond the first occurrence,
columns with one observed value, and entirely missing columns.

Inputs must be nonempty DataFrames with unique, nonempty string column
names. Analysis does not remove rows, impute values, or change the input.

Use development or training data when these findings guide pipeline
decisions. Reserved test data must remain outside search decisions.
Duplicate counts alone do not establish whether rows are independent.

## Development Dataset Profiling

`profile_dataset(X)` combines column-type detection, quality checks,
observed counts, and unique observed counts into a JSON-compatible report.

`analyze_class_distribution(X, y)` validates classification inputs and
reports class counts, percentages, and largest-to-smallest class ratio.
Unused categorical target levels are excluded.

`profile_classification_dataset(X, y)` combines both reports. The target
must remain separate from features, with matching row indexes.

Schema detection recognizes real numbers stored in object columns,
boolean values, text categories, and datetime dtypes. Mixed values,
complex numbers, timedeltas, and unsupported objects are reported under
`unsupported_columns`. Detection does not convert values.

These are profiling components for the Data Scientist Agent. They do not
yet implement autonomous feature selection or agent reasoning. Numeric
detection does not guarantee finite values or training compatibility.
Nested objects can be identified by schema detection, but are not
supported by the combined quality/profile workflow.

Use development data for analysis that influences pipeline decisions.
Reserved test data must remain outside those decisions. Class balance
alone does not establish split feasibility or justify a particular model.

## Classification Feature Recommendations

`recommend_classification_features(X)` recommends numeric and text
features from development data. Each candidate is checked using
`validate_feature_columns`. Input values are never converted or modified.

The report preserves column order within each feature group and explains
every exclusion. Constant observed values, all-missing features, invalid
numeric values, unsupported objects, boolean columns requiring conversion,
and datetime columns requiring feature engineering are excluded.

`ready_for_feature_validation` means the proposed feature selection passes
the existing feature validator. It does not certify target validity,
split feasibility, leakage safety, or overall readiness for training.
If no usable features remain, the report includes validation errors.

These recommendations remain separate from pipeline execution. Review
them before using them to configure a search. Reserved test data must not
guide feature recommendations.

## Numeric Distributions and Outlier Reporting

`analyze_numeric_distributions(X, numeric_columns=...)` reports observed
and missing counts, minimum, maximum, mean, median, population standard
deviation (ddof=0), quartiles, and interquartile range.

Outliers are observed values strictly below Q1 - 1.5 * IQR or above
Q3 + 1.5 * IQR. Values exactly on either boundary are not flagged.
Outlier percentages use observed values as the denominator.

`profile_numeric_dataset(X)` extends the basic feature profile with
numeric distributions. Invalid, all-missing, or numerically overflowing
columns receive skip reasons while valid summaries remain available.
Classification profiling now includes this numeric report.

Reports preserve input values and rows. Outlier flags do not prove errors
and do not automatically trigger removal, clipping, or transformation.
Use development data only when these reports guide pipeline decisions.

## Categorical Distributions and Cardinality

`analyze_categorical_distributions(X, categorical_columns=..., top_k=10)`
reports observed/missing counts, unique observed categories, the
unique-to-observed ratio, and category frequencies.

Percentages use observed values as the denominator. Categories are
ordered by descending frequency, with text ordering used to resolve ties.
Unused pandas categorical levels are excluded.

`top_k` limits displayed categories. Remaining category and observation
counts preserve information about categories outside that limit.

`profile_feature_distributions(X, top_k=10)` combines numeric and
categorical summaries. Invalid or all-missing categorical columns receive
skip reasons. Classification reports include both distributions.

Reports do not modify data or automatically exclude high-cardinality
features. Observed cardinality helps assess potential encoding size, but
does not establish leakage or the usefulness of a feature. Use development
data when these summaries influence pipeline decisions.

## Dataset Risk Reporting

`analyze_classification_risks(X, y)` reports development-data review
signals with column references, evidence, and explanatory messages.
Classification profiles include these findings under `risks`.

Current checks cover:
- Features equal to the target on every development row.
- Text columns where every observed value is unique.
- Repeated feature rows, regardless of target values.
- Classes with fewer than two rows.
- Datetime columns requiring split-protocol review.

Findings do not automatically remove columns, modify rows, or change the
evaluation protocol. Equality with the target warrants provenance review;
it does not establish how the feature was created. Unique text values do
not prove identifier status, and datetime columns do not prove temporal
dependence.

`review_required` indicates that these checks produced findings.
`leakage_assessment` remains `not_certified`, including when no findings
exist. Transformed target leakage, feature availability at prediction
time, group dependence, and other leakage mechanisms require further
checks and domain context.

Use development inputs only when risk findings guide pipeline decisions.

## Data Scientist Deterministic Assessment

`assess_classification_dataset(X, y, validation_fraction=..., random_seed=...)`
combines development-data profiles, feature recommendations, risk findings,
and an actual stratified holdout feasibility check. Recommended features
are also validated on the resulting training partition. No model is fitted.

Decision states:
- blocked: target-copy concerns, invalid feature selection, failed split,
  or invalid training-partition features require resolution.
- review_required: technical checks pass, but risk findings require review.
- eligible_for_search: implemented technical checks pass without findings.

Invalid configuration is rejected before profiling. Invalid classification
inputs raise an error rather than producing an assessment.

Every returned report passes the assessment JSON contract and internal
consistency checks for decisions, feature partitions, risk metadata, and
split counts. Validation does not authenticate the source dataset or fully
validate every nested statistical field.

Leakage remains not_certified in every state. Eligibility does not prove
absence of leakage or guarantee model performance. Excluded features and
risk findings remain visible; the assessment does not execute a search.

This is the deterministic assessment layer for the Data Scientist Agent.
LLM reasoning, orchestration, and downstream decision enforcement remain
separate implementation steps.

## Assessment-Gated Population Search

`run_assessed_population_search(...)` assesses copies of live development
inputs before calling population search. Search uses the assessment's
recommended numeric and categorical feature columns.

Blocked and review_required assessments raise AssessmentSearchBlocked
before search starts. The exception exposes an independent assessment
report through its assessment attribute. This wrapper currently provides
no review override.

Eligible calls return assessment and search_result. Existing search
budgets, LLM options, checkpoint callbacks, and resume inputs are forwarded.
Underlying search remains responsible for validating its own options and
resume compatibility.

The cooperative search timeout applies to population search, not the
preceding assessment. Eligibility does not certify leakage safety.
Direct calls to run_population_search do not use this assessment gate.

Run `python -m scripts.demo_assessed_search` for a real bounded search.
The demo reserves test rows first, assesses and searches development rows
only, and prints validation performance without scoring the reserved test.
This demo does not persist its assessment or search result.

## Data Scientist Advisory LLM Reasoning

`reason_about_dataset(client, assessment, ...)` requests structured
interpretation of a validated deterministic assessment. It preserves
assessment status and does not execute suggested actions or start search.

The evidence catalog excludes raw rows, class labels, and categorical
values. It includes measured summaries, column names, risk messages,
and explicit coverage counts. Column and finding details are capped;
oversized evidence is rejected before the client call. This is not an
anonymization guarantee.

Responses must follow the reasoning contract, reference existing evidence
IDs, and retain the measured equal_counts or unequal_counts class-balance
state. Unknown references, unsupported actions, invalid JSON, nonfinite
values, and status changes are rejected.

Every reasoning result sets narrative_review_required to true. Structural
validation and valid citations do not prove factual accuracy, appropriate
recommendations, or correct interpretation. Geographic representativeness,
future distribution changes, and performance benefits require additional
evidence. LLM output cannot resolve assessment blockers.

The local demo uses Ollama qwen2.5:3b. A real response passed structural
checks but initially contradicted equal class counts in its narrative.
Explicit measured class-balance grounding was added. A later concise
response passed with equal_counts. CPU inference also exceeded a
120-second timeout; the concise demo completed with a 300-second allowance.

Run:
python -m scripts.demo_data_scientist_reasoning --model qwen2.5:3b --timeout 300

This implements advisory reasoning. Critic evaluation, review resolution,
orchestration, and persistence remain separate work.

## Assessment and Advisory Reasoning Memory

LocalMemoryStore publishes complete JSON records without replacing an
existing record ID and cleans temporary files after publication failures.

Assessment records preserve the deterministic report, development-data
fingerprint, runtime environment, dataset version, and evaluation protocol.
Building a record recomputes the assessment against the supplied data.
verify_assessment_record checks the current environment, fingerprint,
and recomputed assessment before reuse with live inputs.

Reasoning records preserve advisory output and bounded evidence, linked
to the exact assessment record ID and canonical SHA-256 content hash.
Saving and loading require the persisted source assessment.
Validation checks the source hash, assessment status, exact evidence,
structured class balance, and evidence references.
narrative_review_required must remain true.

Run the real demonstration:
    python -m scripts.demo_assessment_memory --model qwen2.5:3b --timeout 300

Records are stored under artifacts/memory/assessments and
artifacts/memory/reasoning. The assessment is saved before requesting
reasoning and remains available if the LLM request fails.

A real Ollama run saved both records and verified their linkage on readback.
This demonstrates persistence and structural consistency, not narrative
accuracy or improved model performance. Suggested actions are not executed.

Hashes detect changes relative to linked content; they do not authenticate
authors or prevent coordinated editing of local files.
Assessment metadata labels are caller supplied. Records do not yet capture
the LLM model digest, generation settings, or complete prompt.
Semantic retrieval and full agent-loop integration remain future work.

## Verified Assessment Memory Retrieval

find_verified_assessments retrieves records for an exact development context:
dataset version, evaluation protocol, data fingerprint, validation fraction,
random seed, and runtime environment must match.

Matching assessments are recomputed against live inputs before being returned.
Original assessment statuses are preserved, including blocked and review_required.
Results are ordered by creation timestamp descending, then record ID descending.

The report includes scanned, verified, returned, and excluded record counts.
The result limit applies after verification. Exclusion counts use the first
mismatching check in metadata, data, split, and environment order.

An explicit max_records budget bounds the number of record files scanned.
Exceeding this budget raises an error instead of returning partial results.
Hidden pending files are ignored. Invalid filenames, malformed records,
and matching assessments with inconsistent recomputed evidence raise errors.

Run the read-only demonstration with an existing reasoning record ID:
    python -m scripts.demo_memory_retrieval --reasoning-id YOUR_REASONING_ID

A real demonstration retrieved the previously saved assessment from live
development inputs and verified its linked advisory reasoning.
It made no LLM request and executed no suggested action.

This is exact-context retrieval. Similar-dataset retrieval, semantic search,
automatic reasoning discovery, and agent-loop integration remain future work.
Retrieved narrative accuracy still requires review.

## Memory-Backed Dataset Assessment

assess_with_memory connects deterministic assessment with verified memory
retrieval and immutable record storage.

An exact verified match returns the existing assessment record. On a miss,
the workflow computes an assessment, builds and saves its record, and checks
readback. The response identifies whether memory was created or reused and
includes retrieval counts measured before any new publication.

Blocked and review-required decisions remain unchanged on reuse.
Invalid inputs, corrupt memory, scan-budget exhaustion, and storage failures
remain visible errors. Returned reports do not share mutable caller inputs.

Run the real-data demonstration:
    python -m scripts.demo_memory_backed_assessment

The demonstration reserves test rows before assessment. A real run assessed
455 development rows and reused the same record on its second call, without
publishing another record. The 114 reserved test rows were not assessed.

Reuse recomputes evidence for verification; no speed improvement is claimed.
No LLM or model training runs in this workflow. Search-gate integration,
reasoning discovery, and the complete agent loop remain future work.
Concurrent callers may publish separate matching records; this workflow
does not provide single-record deduplication across concurrent requests.

## Memory-Backed Assessment Search Gate

run_assessed_population_search optionally accepts assessment_store,
dataset_version_id, evaluation_protocol_id, and max_memory_records.

With memory enabled, the gate creates or reuses an exact-context verified
assessment through assess_with_memory. Search starts only when its status
is eligible_for_search. Blocked and review-required records prevent search
even when retrieved from memory.

Successful responses include assessment_memory with the source record ID,
canonical content hash, created/reused indicator, and retrieval summary.
Calls without memory retain their existing response structure.

Search controls, checkpoint callbacks, and resume inputs continue to be
forwarded. Assessment verification occurs before population search and
outside its active-time budget. A completed assessment remains saved if
the subsequent search fails.

Run the real demonstration:
    python -m scripts.demo_memory_backed_search

A real run reused a verified assessment for 455 development rows, completed
6 evaluations, and reported validation macro F1 of 0.9765221878224974.
The 114 reserved test rows were not used for assessment or search.
This is a functional demonstration, not evidence that memory improves accuracy.

The assessment link is returned by the wrapper and can be persisted through
build_assessed_search_record. Linked checkpoints are also supported.
Advisory reasoning is not automatically executed or used to override the gate.

## Saved Search Assessment Provenance

Search records optionally include assessment_reference containing the saved
assessment record ID and canonical SHA-256 content hash. Older records without
this field remain valid.

build_assessed_search_record builds a linked search from a memory-backed gate
response. It verifies the response assessment and source hash, derives dataset
and protocol metadata from the source, and records its development fingerprint.
Conflicting supplied fingerprints are rejected.

Linked searches require matching selected feature lists, validation fraction,
random seed, and development fingerprint. The source must be eligible_for_search.

save_search_record requires an assessment store for linked records and verifies
the source before publication. load_search_record validates saved searches and
verifies linked sources on readback. Missing or changed sources raise errors.

Run the real saved-search demonstration:
    python -m scripts.demo_memory_backed_search

A real search completed 6 evaluations, saved its assessment reference, and
verified the complete record on readback. The 114 reserved test rows stayed
outside assessment and search.

Structural search validation alone does not resolve external references.
Direct LocalSearchStore operations remain low-level storage operations; callers
should use the validated save/load helpers when assessment provenance matters.

Hashes establish content consistency, not authorship or proof of execution.
Configuration remains caller supplied; verification checks the assessment-
related settings, not every search-control value against execution.
Historical linkage verification does not require the current runtime to match
the assessment environment. Live reuse performs that separate runtime check.
Checkpoint builders accept assessment references for linked persistence.

## Checkpoint Assessment Provenance and Resume

Checkpoint records optionally contain assessment_reference with the saved
assessment ID and canonical content hash. Existing unlinked checkpoints
remain supported.

validate_checkpoint_assessment verifies the source hash, eligibility,
dataset/protocol metadata, feature selections, split settings, development
fingerprint, and agreement between checkpoint and assessment environments.

The save_search_checkpoint, load_search_checkpoint, and
latest_search_checkpoint helpers verify linked sources. Direct checkpoint
storage operations validate structure but do not resolve external references.

Linked resume requires an assessment store. prepare_search_resume verifies
the source against live data and the current runtime before returning state.
The search engine forwards the store into this guard. The memory-backed gate
also requires its retrieved assessment reference to match the checkpoint.

Checkpoint callbacks must explicitly supply assessment_reference when
building linked records, including subsequent resumed-generation records.
The reference is not automatically inserted into callback state.

Run the real interrupted-search demonstration:
    python -m scripts.demo_assessment_checkpoint_resume

A real run saved linked generation 1, interrupted, then resumed and saved
linked generation 2. It performed 3 new evaluations for 6 total evaluations,
preserved the original checkpoint bytes, and retained the assessment reference.
The 114 reserved test rows stayed outside assessment and search.

Resume remains mutation/crossover-only; LLM-enabled checkpoint resume is
unsupported. Content hashes establish consistency, not authorship or proof
of execution. Caller-supplied metadata does not certify dataset provenance.

## Research Agent Hypothesis Proposals

`backend/agents/research.py` provides `propose_research_hypotheses`
and `validate_research_hypotheses`.

The Research Agent uses the existing bounded assessment evidence to
select up to three distinct supported comparisons:
- Logistic regression versus random forest.
- Standard scaling versus no scaling for logistic regression.
- No class weighting versus balanced class weighting with a fixed model.

The LLM supplies comparison choices, evidence references, rationale,
and limitations. Python constructs each hypothesis statement from the
selected comparison. The final report follows
`contracts/research-hypotheses.v1.schema.json`.

Validation preserves the deterministic assessment status, rejects
unknown evidence references and duplicate identifiers or comparisons,
and requires target evidence for class-weight comparisons.
Scaling proposals require recommended numeric features.
Invalid configuration or assessment prevents an LLM call.
Client failures and invalid responses remain visible.

Evidence IDs provide context; they do not select experiment columns.
These proposals do not authorize execution or override blocked or
review-required assessments. `hypothesis_review_required` remains true.
Free-text rationale and limitations are not factually certified.
Hypotheses require controlled experiments before any improvement claim.
This component does not perform literature retrieval, experiment
planning, model fitting, or hypothesis testing.

Run the local demo with:
`python -m scripts.demo_research_agent --model qwen2.5:3b --timeout 300`

The demo reserves 114 test rows before assessing 455 development rows.
It requests hypotheses without executing a model comparison.

## Controlled Experiment Comparison Planner

`backend/agents/experiment_planner.py` provides
`plan_research_comparisons` and `validate_comparison_plan`.
Plans follow `contracts/comparison-plan.v1.schema.json`.

The planner accepts validated research hypotheses, an eligible
deterministic assessment, and a valid logistic regression or random forest
reference.
Blocked and review-required assessments raise AssessmentPlanningBlocked.

Each hypothesis produces a baseline and candidate:
- Scaling: none versus standard for all recommended numeric features,
  with the model and other settings fixed.
- Class weighting: null versus balanced, with the model and other
  settings fixed.
- Model family: logistic regression versus random forest, preserving
  preprocessing and class weighting. The forest uses 100 trees,
  unlimited depth, minimum leaf size 1, sqrt feature sampling, and
  the assessment seed. This compares whole model configurations.

Feature selection, validation fraction, and seed come from the assessment.
The primary metric is validation macro F1.
Each pair plans two evaluations; the complete plan must fit the caller's
budget of two to six evaluations. No hypotheses are silently dropped.
Repeated pipelines across pairs are counted separately.

Plans record a positive finite timeout per evaluation. This module
does not execute models or enforce elapsed time; an executor must do so.
Validation reconstructs expected variants and checks source content
hashes, settings, ordering, and evaluation counts.
Hashes identify content; they do not authenticate its origin.
Plan validation does not verify live dataset values or certify
free-text research rationale.

Run `python -m scripts.demo_experiment_planner` for a hand-authored
three-hypothesis demonstration using 455 development rows and
114 reserved test rows. The demo performs no model fitting or LLM call.

## Timed Controlled Comparison Execution

`backend/agents/comparison_execution.py` provides
`execute_comparison_plan`.

Before starting workers, the executor validates the complete plan against
its research, assessment, and reference pipeline. It recomputes the
assessment from live development inputs using the planned split settings
and rejects changed measured assessments.

Each baseline and candidate runs sequentially through
`evaluate_with_diagnostics`, with the planned timeout, feature columns,
validation fraction, and seed. Workers reproduce the same stratified
holdout from the same input snapshots and settings.
Each planned evaluation is attempted once; repeated pipelines across
pairs are evaluated separately. Failed attempts are counted and are not
retried. Later evaluations continue after a worker failure.

Results preserve accuracy, macro F1, convergence flags, structured
category/message warnings, and evaluation durations.
Timeouts, worker failures, and malformed diagnostics produce explicit
failure records without fabricated metrics.
A pair receives a macro F1 delta only when both evaluations complete.
Pairs with non-converged fits retain their measured delta but are marked
not_converged. Incomplete pairs have a null delta.

Results record the plan content hash and the actual development-data
fingerprint. Matching assessment summaries alone does not prove identity
with earlier raw dataset rows.
The executor does not persist records, promote models, or establish
statistical significance. Durations exclude preflight assessment checks.
There is no separate whole-plan deadline.

Run `python -m scripts.demo_comparison_execution` for real timed
evaluations of hand-authored hypotheses on 455 development rows.
The 114 reserved test rows remain outside assessment and execution.
The demonstrated unscaled logistic regression reaches its iteration
limit; its scaling comparison therefore requires convergence review.

## Persisted Controlled Comparison Records

`backend/memory/comparison_records.py` provides build, validate, save,
load, and live verification helpers for records following
`contracts/comparison-record.v1.schema.json`.

Records contain independent snapshots of the assessment, research
hypotheses, reference pipeline, comparison plan, and execution result.
They include a canonical UUID, timezone-aware creation timestamp,
dataset version label, and evaluation protocol label.

Validation reconstructs the expected plan and checks source hashes,
execution settings, comparison ordering, fingerprint dimensions,
evaluation counts, diagnostic states, and exact macro F1 deltas.
Completed, non-converged, and failed evaluations remain distinguishable.
Incomplete pairs require null deltas; failed evaluations cannot carry
fabricated metrics or convergence flags.

The builder verifies the execution fingerprint against supplied live
development inputs and recomputes their assessment.
`verify_comparison_record` repeats those checks when live inputs are
available. Loading validates internal consistency without fitting models.

Saving uses LocalMemoryStore's immutable publication: an existing record
ID cannot be replaced. The execution demo saves under
`artifacts/memory/comparisons`, reads through a fresh store instance,
and verifies the loaded record against development inputs.

These checks establish consistency and input identity, not authenticity
of execution or statistical significance. Dataset and protocol labels
are caller-supplied metadata. Records do not include a runtime environment
snapshot, code provenance, model promotion, or Critic decisions.
Research rationale still requires factual review.

Run `python -m scripts.demo_comparison_execution` for real evaluations
and verified persistence. Reserved test rows remain outside assessment
and comparison execution.

## Deterministic comparison Critic

`backend/agents/critic.py` reviews validated persisted comparison records
without fitting models or requesting LLM output.

`critique_comparison_record` classifies each comparison using recorded
evaluation status, convergence diagnostics, and validation macro F1.
The default minimum absolute delta is 0.01. Differences exactly equal
to the threshold are classified as no material difference.

Failed evaluations are inconclusive. Non-converged fits remain
inconclusive even when their recorded delta exceeds the threshold.
Other comparisons may favor the candidate or baseline on the recorded
development holdout only.

`validate_comparison_critique` reconstructs the expected review and checks
its source record hash, classifications, metrics, threshold, and flags.
This checks consistency; it does not authenticate execution.

The review always requires review and disallows model promotion.
It does not establish statistical significance, generalization, leakage
safety, research narrative accuracy, or model cost tradeoffs.

Run the demonstration against an existing comparison record:

    python -m scripts.demo_comparison_critic --record-id <comparison-record-uuid>

The demonstration loads the saved record and validates its Critic review.
It performs no training, LLM request, or model promotion.

## One-cycle comparison Supervisor

`backend/agents/comparison_supervisor.py` connects verified assessment
memory, LLM research proposals, deterministic comparison planning,
timed diagnostic execution, comparison persistence, and Critic review.

`run_comparison_supervisor` validates controls and a logistic regression
or random forest reference before assessment publication. Blocked or review-required
assessments stop the cycle before research or model execution.

Research proposals use a schema-enforced hypothesis limit. The effective
limit is the smaller of `max_hypotheses` and `max_evaluations // 2`.
Each comparison requires two evaluations. Duplicate comparisons and
invalid proposals remain rejected; no hypotheses are silently discarded.

Execution uses the assessment's recommended feature columns.
Research evidence IDs cite assessment facts and do not select a feature
subset. Free-text rationale and limitations require factual review.

The Supervisor saves the validated comparison, loads it back, compares
its content hash, and verifies it against live development inputs before
constructing and validating the Critic review.

Worker failures and non-convergence remain recorded and may produce
inconclusive reviews. Research, publication, and verification failures
propagate instead of returning a successful cycle. Assessment records
and already-published comparison records may remain after later failures.

The returned status is `review_required`, and promotion is disallowed.
The comparison record is persisted; the returned Supervisor response and
Critic review are not separately persisted by this function.

Run the real local demonstration:

    python -m scripts.demo_comparison_supervisor --model qwen2.5:3b --timeout 300

The demo reserves test rows before assessment and requests one hypothesis.
It executes development-data comparisons only. A completed cycle does
not establish generalization, narrative accuracy, or statistical significance.

This entry point runs one comparison cycle. Adaptive feedback, repeated
cycles, and integration with evolutionary search remain separate work.

## Critic-guided evolutionary search

`backend/agents/critic_guided_search.py` connects validated comparison
Critic outcomes to bounded evolutionary population search.

`select_critic_search_parents` validates the review against its comparison
record. A conclusive candidate advantage selects the candidate pipeline.
A baseline advantage or no material difference selects the baseline.
Failed and non-converged comparisons supply no parents. Identical
selected pipelines are deduplicated. No eligible parents causes rejection.

`run_critic_guided_population_search` verifies the comparison against live
development inputs before selecting parents. It preserves the reviewed
validation fraction, random seed, dataset identifier, and protocol identifier.
The assessment gate supplies the recommended feature columns.

Positive finite time limits and positive integer generation, evaluation,
offspring, survivor, and memory controls are required. Search runs through
the existing assessed population-search implementation with explicit
generation, evaluation, and search-time budgets.

The response includes the source comparison ID and content hash,
the validated Critic review, selected parents, and assessed search output.
Promotion remains disabled. This bridge does not persist its response
or search result and does not request LLM mutations.

Run the real demonstration using a saved comparison:

    python -m scripts.demo_critic_guided_search --record-id <comparison-record-uuid>

The demo reserves test rows before rebuilding development inputs.
Search and assessment use development data only. Holdout-based parent
selection does not establish generalization or statistical significance.

This bridge connects one reviewed comparison record to one bounded search.
Repeated adaptive cycles and durable records linking the search to its
source comparison remain separate work.

## Persisted Critic-guided search provenance

`backend/evolution/critic_provenance.py` builds, saves, and loads
assessment-linked search records with verified comparison and Critic guidance.

The search configuration contains `critic_guidance`: the source comparison
ID and content hash, the Critic review, and the selected initial parents.
The existing search-record schema and assessment reference remain unchanged.

Validation loads both persisted sources and checks assessment content,
dataset and protocol identifiers, development fingerprint, reviewed settings,
Critic consistency, parent selection, and first-generation parents.
Recorded generation and evaluation totals must remain within their budgets.

Use `build_critic_guided_search_record`,
`save_critic_guided_search_record`, and `load_critic_guided_search_record`
with both an assessment store and a comparison store. Loading reverifies
the source links, so missing or changed sources cause rejection.

These specialized helpers enforce Critic provenance. Generic search-record
helpers do not verify the additional comparison and Critic guidance.
Content hashes check consistency and do not authenticate model execution.

The real Critic-guided search demo now saves its search and verifies all
source links on readback:

    python -m scripts.demo_critic_guided_search --record-id <comparison-record-uuid>

The search bridge itself still returns an in-memory response; persistence
is explicitly performed by the demo or its caller. Reserved test rows
remain excluded, and model promotion remains disabled.

## Bounded research-to-search workflow

`backend/agents/research_search_workflow.py` connects one comparison
Supervisor cycle to Critic-guided evolutionary search and verified persistence.

`run_research_search_workflow` requires explicit comparison and search
evaluation budgets whose sum cannot exceed the total evaluation budget.
Invalid search controls are rejected before the comparison phase starts.
The comparison Supervisor validates its own inputs and controls.

The comparison phase assesses development inputs, requests schema-validated
research hypotheses, plans controlled comparisons, executes timed workers,
persists the comparison, and constructs a verified Critic review.

If no comparison provides a conclusive parent, the workflow returns
`no_conclusive_comparison` with the saved comparison and no search record.
Otherwise, it runs bounded mutation search and saves an assessment-linked
search with verified comparison and Critic provenance.

Search readback reverifies both source stores and must equal the published
record. Total evaluations count comparison attempts plus search evaluations.
Errors propagate; already-published records may remain after later failures.

The total evaluation budget does not impose a single whole-workflow time
deadline. Research timeout, per-evaluation timeout, and search timeout are
separate controls.

The workflow response is returned in memory. Comparison and search records
are persisted, but a separate workflow record is not created. Promotion is
disabled, and research narratives still require factual review.

Run the real local demonstration:

    python -m scripts.demo_research_search_workflow --model qwen2.5:3b --timeout 300

The demo uses an eight-evaluation total budget, reserves test rows before
assessment, and performs all comparisons and search on development data.
A completed workflow does not establish generalization or significance.

This implements one complete research-to-search pass. Repeated adaptive
feedback cycles remain separate work.

## Adaptive Supervisor cycles

`backend/agents/adaptive_supervisor.py` repeats the persisted research-to-search
workflow with a shared evaluation budget, cycle limit, and patience stopping.

Each cycle reserves a comparison budget and limits search to the remaining
evaluation allocation. Actual evaluations are counted cumulatively.

Measured validation macro F1 and model family inform the next research
objective. The best converged pipeline updates the next planning reference,
whether it uses logistic regression or random forest. The best logistic
regression pipeline remains available separately for inspection.

The first search establishes the observed baseline. Subsequent cycles reset
patience only when improvement strictly exceeds `minimum_improvement`.
Stopping includes patience, cycle limit, exhausted or insufficient budget,
and inconclusive comparisons. Errors propagate without silent retry.

Cycle comparison and search records are persisted and verified. The adaptive
summary is returned in memory. Promotion remains disabled.

Run:

    python -m scripts.demo_adaptive_supervisor --model qwen2.5:3b --timeout 300

The real demonstration completed two cycles using ten of twelve evaluations
and stopped on patience. Reserved test rows remained unused.

Repeated selection on one holdout can overfit validation data. These results
do not establish generalization or significance. Research narratives require
factual review.

## Planning with both model families

Comparison planning accepts logistic regression and random forest references.
Existing logistic regression comparison recipes remain unchanged.

For a random forest reference:
- The family comparison preserves its forest parameters and constructs a
  logistic regression baseline with C=1.0 and max_iter=500.
- The scaling comparison constructs two logistic regression counterparts;
  only their numeric scaler differs.
- The class-weight comparison keeps the forest family and other settings
  fixed, comparing null with balanced.

For family comparisons, balanced_subsample is normalized to null on both
models because logistic regression does not support balanced_subsample.
Other shared class-weight settings are preserved. Scaling counterparts also
use null when the forest reference uses balanced_subsample.

Evidence IDs cite assessment facts; they do not select feature columns.
Run `python -m scripts.demo_multimodel_planning` to execute, persist, and
verify all three comparisons from a forest reference. Reserved test rows
remain outside assessment and execution. Non-converged fits require review,
and the adaptive Supervisor continues to prohibit model promotion.

## Repeated development comparison evaluation

`evaluate_repeated_comparisons` evaluates fixed planned pipelines across
two to ten unique development split seeds. It validates the source plan,
checks the live assessment, and checks every requested split's eligibility
before starting workers. Requests exceeding the whole evaluation budget
are rejected without partial execution. The maximum budget is 60 fits.

Each pair uses the same split seed, selected columns, validation fraction,
and timeout. Pipeline parameters, including random forest random_state,
remain fixed across splits. Worker failures are recorded without retries;
later pairs continue within the declared budget.

Reports preserve per-seed metrics, convergence warnings, failures, counts,
the source plan and its hash, and the live development fingerprint.
Summaries include only pairs where both fits converged. They report mean
scores, paired mean delta, sample standard deviation when at least two
pairs qualify, delta range, and directional win/tie counts. Missing usable
pairs produce null statistics rather than fabricated scores.

Run `python -m scripts.demo_repeated_comparison_evaluation` for all three
forest-reference comparisons on seeds 17, 23, and 42, requiring 18 fits.
The demo writes finite JSON under
`artifacts/evaluations/repeated_comparisons` and checks exact JSON readback.
This readback checks serialization; it does not authenticate execution or
provide a domain-validated immutable memory record.

Reserved test rows remain excluded. Overlapping holdouts are dependent;
these descriptive summaries do not establish statistical significance or
generalization. Excluding failed or non-converged fits can bias summaries,
so inspect coverage alongside scores. Development-based candidate selection
can retain selection bias. Model promotion remains disabled.

## Controlled scaling convergence study

Run `python -m scripts.demo_scaling_convergence` to compare unscaled and
standard-scaled logistic regression at prescribed iteration limits of
500, 5000, and 20000, using development split seeds 17, 23, and 42.

Both pipelines in each pair share C=1.0, null class_weight, and the same
iteration limit. Each fit has a 30-second timeout. The study runs 18 fits
and saves the complete finite JSON report with exact readback verification.
These are prescribed conditions, not automatic retries.

The demonstrated run on 455 breast-cancer development rows produced:
- 500 iterations: zero converged pairs; all three unscaled fits failed
  to converge, so summary statistics were null.
- 5000 iterations: all three pairs converged; mean scaling macro F1
  delta was 0.03121823, with sample standard deviation 0.03039091.
- 20000 iterations: all three pairs converged with the same summary.

This supports using 5000 iterations for subsequent controlled studies on
this dataset; it does not guarantee convergence on other datasets.
Existing planner recipes remain unchanged. The 114 reserved test rows
were excluded, and overlapping development splits do not establish
statistical significance or generalization. Model promotion remains disabled.

## Random-search baseline

`run_random_search` provides a bounded baseline for comparison with
mutation-only evolutionary search. It evaluates the supplied reference
first, then samples unique configurations uniformly without replacement
from the Cartesian product of the supported mutation choices.

The search remains within the reference model family. Logistic regression
varies C, numeric scaling, and class_weight while keeping max_iter fixed.
Random forest varies tree count, depth, leaf size, max_features,
class_weight, and numeric scaling while keeping random_state fixed.
Valid reference values outside the standard grids remain available in
each relevant dimension, matching values retained during mutation.

Sampling and development split seeds are explicit. Each attempted fit,
including failures and non-convergence, consumes the evaluation budget.
Failed fits are not retried. Only converged completed fits enter ranking.
The remaining search time caps each worker timeout; search-space exhaustion
and time limits can stop execution before the evaluation cap.

Run `python -m scripts.demo_search_baselines` for a real comparison with
mutation-only evolutionary search. Both receive the same reference,
development split, feature columns, eight-evaluation cap, per-fit timeout,
and search timeout. Logistic max_iter is 5000 for this demonstration.
Reports retain actual counts, controls, full results, and JSON readback.

The demonstrated breast-cancer run used eight evaluations per strategy;
both achieved validation macro F1 of 0.97652219. This single run does not
establish a superior strategy. Broader comparisons require multiple
datasets and search seeds. Reserved test rows remain excluded, and no
LLM request or model promotion is performed.

## Multidataset search baseline benchmark

`python -m scripts.benchmark_search_baselines` compares random and
mutation-only evolutionary search across numeric datasets and joint
split/search seeds. Every assessment is preflighted before fitting.
The benchmark checks the whole evaluation cap, saves each completed
paired case, and reports actual counts and paired coverage.

The default duplicate policy preserves rows for assessment review.
The explicit `--duplicate-policy unique_features` variant rejects
conflicting duplicate labels and removes repeated feature rows before
the outer split. Original and retained counts are recorded; this
dataset transformation must be disclosed.

Run:

    python -m scripts.benchmark_search_baselines --datasets iris wine breast_cancer --seeds 17 23 42 --max-evaluations 8 --total-max-evaluations 144 --duplicate-policy unique_features

Measured results and limitations:
`research/results/search_baseline_pilot_v1.md`.

All 144 fits were used. Random search won two paired runs; seven tied.
Mutation-only evolution showed no observed advantage in this pilot.
No LLM-guided strategy was evaluated. Reserved test rows remained excluded.

## Grid-bounded LLM search ablation

`GridBoundedBenchmarkClient` restricts logistic regression proposals to
the reference's reachable mutation grid, keeping max_iter and model family
fixed. It constrains the response schema and independently checks returned
pipelines. Out-of-grid responses are rejected without repair.

The client caps actual provider calls and per-call timeouts. It records
valid responses, failures, budget-exhausted requests, response hashes,
original prompt hashes, and model-call durations. Valid proposals can
still duplicate existing candidates. Budget-exhausted search attempts
do not create additional provider calls.

Run:

    python -m scripts.demo_llm_search_ablation --model qwen2.5:3b --timeout 300 --max-llm-calls 2

The pilot gives random, mutation-only, and LLM-guided search eight fits
each and a common 600-second search cap. Its two valid model responses
included one duplicate and one new candidate. All three strategies reached
the same best development macro F1; model calls added 75.33 seconds.

Measured evidence and limitations:
`research/results/llm_search_ablation_pilot_v1.md`.

This is a one-dataset, one-seed pilot. It does not establish an LLM benefit
or generalization. Reserved test rows remain excluded; promotion is disabled.

## Measured feedback and novelty constraints

LLM search feedback includes bounded best converged results, recent
measurements, and recent failed evaluations, with complete cache counts.
Non-converged fits remain visible but are excluded from the best-results
list. Feedback contains pipeline specifications and measured summaries.

`generate_llm_offspring` accepts excluded pipelines. Core search supplies
both measured and failed caches. The response schema excludes those
pipelines, current parents, and earlier accepted proposals from the same
call. Python duplicate checking remains active. Unevaluated mutation
siblings can still be duplicates during population assembly.

The existing model-call, evaluation, and deadline budgets remain unchanged.
No automatic retry or fabricated score is introduced.

The controlled repeat retained the original reference and fit controls.
All three strategies again reached macro F1 of 0.97652219. Recorded model
calls took 143.90 seconds. This validates execution of the richer guidance,
not a demonstrated score improvement.

Measured evidence:
`research/results/llm_feedback_history_pilot_v1.md`.

## LLM novelty and call scheduling

LLM proposal exclusions now include measured and failed caches plus the
current generation's pipelines. The grid-bounded benchmark client checks
whether any permitted response remains before starting a provider call.

The client exposes remaining_calls. Offspring generation stops requesting
proposals when that budget reaches zero; clients without this capability
retain their existing behavior. Unattempted parents are reported by the
offspring helper. Provider failures remain recorded as failed attempts.

LLM lineage respects skipped_duplicate proposal status, including
duplicates known from earlier generations.

The measured pilot and the distinction between its original trace and
subsequent fixes are documented in
research/results/llm_novelty_efficiency_pilot_v1.md.
It showed no best-score improvement and does not establish a speed benefit.

## Multidataset LLM search ablation

scripts/benchmark_llm_search_ablation.py compares random, mutation-only,
and LLM-guided search using declared per-case and whole-study fit/call caps.
Every dataset/seed assessment is checked before any search starts.
Duplicate preparation reuses the existing explicit benchmark policy.

Each case saves full strategy results and provider-call records.
Paired summaries remain separate by dataset and baseline.
Reserved test rows remain outside search and evaluation.

The measured pilot completed 216 fits and 18 provider calls.
Its LLM-guided arm won once against random search and twice against
mutation-only search. The breast-cancer seed-17 winner was a mutation of
the reference, rather than either LLM proposal. Arm-level performance
must therefore be distinguished from direct proposal attribution.

See research/results/multidataset_llm_ablation_pilot_v1.md for scores,
cost, provenance, reproduction, and limitations.

## Read-only LLM proposal attribution

backend/evolution/llm_attribution.py reconstructs proposal admission,
recorded evaluation outcomes, first introductions and descendant ancestry
from complete population-search histories starting at generation 1.

Cached outcomes are counted once. Completed, failed and unrecorded
evaluations remain distinct. Nonconvergence is preserved alongside metrics.
History gaps and inconsistent records are handled explicitly.

scripts/demo_llm_attribution.py reads a saved multidataset benchmark,
writes a separate finite JSON report, checks readback and verifies that
the source benchmark content has not changed. It performs no searches,
fitting or provider requests.

The measured nine-case analysis found 16 admitted proposals:
14 completed evaluations and two without recorded evaluation.
See research/results/llm_proposal_attribution_v1.md for winner provenance,
participation counts, reproduction and limitations.
Recorded ancestry must not be described as a causal treatment effect.

## LLM runtime provenance

OllamaClient accepts optional generation_options for temperature, seed,
num_predict, and num_ctx. EvoMind validates these controls before requests.
Omitting options preserves provider or model defaults. Accepted bounds
are EvoMind policy limits, not every model's supported capacity.

Both LLM ablation scripts accept --generation-options as a JSON object.
Requested settings reach the provider and are recorded in saved runtime
snapshots. Historical reports remain unchanged. Changing these settings
defines a different experimental configuration.

collect_llm_runtime_provenance reads GET /api/tags with a bounded timeout.
It records the installed model name, digest, selected model details,
UTC collection time, requested settings, code provenance, and runtime
environment. Missing or invalid metadata never produces a fabricated digest.

Run the metadata-only demo:

    python -m scripts.demo_llm_runtime_provenance --model qwen2.5:3b

An optional argument for either LLM ablation script is:

    --generation-options '{"temperature": 0, "seed": 17, "num_predict": 512, "num_ctx": 4096}'

The snapshot does not attest which model served a later generation request.
The Ollama server version and unspecified effective defaults are not captured.
A dirty commit does not identify all executed source contents. Recorded
settings and seeds do not guarantee identical responses, higher scores,
or generalization. Metadata lookup time is separate from generation-call
timing and does not consume the model-call budget.

## Hosted LLM providers

OpenAIClient and AnthropicClient implement the existing LLMClient interface
using Python's standard HTTP library. No provider SDK is required.
OpenAI uses POST /v1/responses; Anthropic uses POST /v1/messages.
Adapters request non-streaming text without tools or automatic retries.
OpenAI requests set store=false; this is not a claim of zero data retention.

create_llm_client selects ollama, openai, or anthropic. Hosted credentials
come from OPENAI_API_KEY or ANTHROPIC_API_KEY in the process environment.
The factory does not read .env files. Credentials are excluded from client
repr and recorded provenance. Returned transport errors use generic messages
without exposing provider response bodies or credentials.

Both LLM ablation scripts accept --provider. Ollama remains the default.
Hosted providers require an explicit --model and accept --max-output-tokens
between 1 and 8192, defaulting to 1024. Ollama generation-options cannot
be applied to hosted providers; Ollama uses num_predict instead.

Inspect available controls without issuing requests:

    python -m scripts.benchmark_llm_search_ablation --help
    python -m scripts.demo_llm_search_ablation --help

The multidataset benchmark completes dataset preflight before constructing
the provider. Provider construction and credential validation occur before
any strategy runs. One provider configuration and provenance snapshot are
shared across cases; each case receives its own grid-bounded call budget.
The single-dataset demo also constructs its provider before search execution.

Hosted adapters append the full JSON Schema to the prompt and validate
returned JSON locally, including novelty exclusions. They do not use native
server-enforced JSON Schema in this implementation. Ollama uses its native
format request. This difference must be reported in cross-provider studies.

Incomplete, unsupported, empty, malformed, or schema-invalid responses are
rejected. Hosted token caps bound output, not total input size or dollar cost.
Provider-reported token usage and resolved response model identity are not
captured by the current provenance collector. Hosted identity is marked
not_observed; no model digest is invented.

Validation so far uses mocked HTTP responses, factory tests, and proposal
integration tests with the existing grid validator and call scheduler.
No live OpenAI or Anthropic performance experiment has been performed.
Adapter support does not establish that either provider improves scores.
Historical Qwen results and their experimental configurations remain unchanged.

## Provider response metadata

OllamaClient, OpenAIClient, and AnthropicClient expose an independent
last_response_metadata snapshot. Each generation attempt clears the
previous snapshot before validating inputs or contacting the provider.

Metadata is captured from a received response before proposal validation.
A rejected or incomplete response can therefore retain reported usage.
A transport failure with no response has no response metadata. Clients
are used sequentially; concurrent calls must use separate client instances.

GridBoundedBenchmarkClient copies the snapshot into each call record under
provider_response_metadata. Calls blocked before provider execution record
null. Saved ablation reports already contain these call records, so no
historical report is rewritten.

The normalizer retains only selected metadata fields, excluding prompts,
response text, and API credentials. Fields include provider-reported model
name, response ID when available, completion reason, and token usage.
Provider-reported model names are not independently verified model identity.

OpenAI input, output, total, cached, cache-write, and reasoning counts remain
separate. Anthropic input, output, cache-read, cache-creation, cache-duration,
and thinking categories remain separate; no combined total is invented.
Ollama prompt_eval_count and eval_count retain their original names.
Ollama provider durations retain their reported nanosecond units, separately
from benchmark wall-clock duration_seconds.

Missing counts remain null rather than zero. Invalid counts are flagged.
Available, partial, unavailable, and invalid usage statuses make completeness
explicit. dollar_cost remains null: token counts alone do not establish
billing cost. Failed requests without returned usage may still incur costs.

Runtime provenance remains a pre-request configuration snapshot. Response
metadata is a separate per-call record. Pricing-aware cost accounting,
live hosted-provider validation, and performance comparisons remain future
research work. Recorded metadata does not establish improved F1 or generalization.

Validation uses normalization tests and mocked integration across all three
providers, including successful proposals, rejection, budget blocking,
snapshot independence, and clearing after transport or input failures.

## Shared mixed-model classification search space

The multidataset LLM benchmark supports `--search-space mixed`.
The default `logistic` mode preserves the existing single-family behavior.

Mixed mode shares one validated grid across random, mutation-only, and
LLM-guided search. The standard grid includes 20 logistic regression and
648 random forest configurations. Both reference configurations precede
offspring or remaining random samples; each strategy requires at least
two fit attempts per case.

Mutation can replace the complete model family. Lineage records this as
one `$.model` change. LLM proposals must satisfy the shared grid and
novelty constraints before evaluation.

Saved mixed search results and checkpoints preserve the grid description
and identity hash. Resume rejects changed or missing grid bounds.
The identity hash detects content changes; it is not authentication.

The breast-cancer pilot completed 48 fit attempts and two evaluated Qwen
proposals. LLM-guided search tied mutation-only search in both cases.
Neither guided winner had LLM ancestry.

Measured results, controls, source hashes, and remaining research
limitations are recorded in
`research/results/mixed_model_llm_ablation_pilot_v1.md`.

## Local classification CSV ingestion

The CSV loader supports bounded, uncompressed UTF-8 files with an explicit
target column. It preserves text, leading zeros, and literal NA/null.
Only empty fields become missing. Invalid headers, malformed rows,
missing targets, and single-class targets are rejected.

Default limits: 10 MiB, 100,000 data rows, and 256 columns.
Provenance records source-byte SHA-256, parser settings, configured limits,
and the parsed-data fingerprint. Loading does not authorize search.

Numeric conversion requires explicit feature names. Invalid or nonfinite
numeric values are rejected. Missing values remain missing and target
labels stay unchanged. Original and converted fingerprints are recorded.

Preparation reserves a stratified test partition, then assesses development
rows only. Test inputs remain separate. Blocked and review-required
statuses remain visible. No preprocessing estimators or models are fitted.

Example command:

    python -m scripts.demo_classification_csv --csv datasets/local/example.csv --target outcome --numeric-columns age income

The demo saves a finite JSON report and verifies readback.
Reports include development-profile summaries; keep sensitive datasets
and reports out of public Git history.

Current scope is explicit-target classification with CSV text and numeric
features. Automatic target inference, regression, Excel ingestion,
datetime feature engineering, and grouped/chronological splitting remain
future work. These checks do not certify absence of leakage.

## Bounded search over prepared CSV data

`run_csv_classification_search` connects CSV preparation to random,
mutation-only, or LLM-guided search over the shared mixed-model grid.

Only eligible development assessments proceed. Blocked or review-required
data starts no search or bounded provider wrapper. Search receives
development rows and the recommended feature selection; reserved test
rows are excluded.

Each invocation runs one strategy. Fit caps range from 2 to 1000,
with explicit per-fit and search timeouts. These are upper bounds,
not guarantees that every permitted fit will execute.

LLM-guided search requires an explicit client, wrapped with grid constraints,
a call cap, and a per-call timeout. Available provider response metadata
is retained in call records. Clients are rejected for other strategies.

Example command:

    python -m scripts.demo_csv_search --csv datasets/local/example.csv --target outcome --numeric-columns age income --strategy mutation_only --max-evaluations 8

The CLI defaults to mutation-only and constructs no provider client for it.
Saved reports include preparation provenance, development assessment,
grid identity, controls, search results, actual fit/call counts, code
provenance, and runtime environment. JSON readback is verified.

Validation includes mocked tests of all three strategies, eligibility
blocking, partition separation, call caps, and returned fit counts.
A synthetic CSV smoke test completed two random-search fits and two
mutation-only fits, with zero provider calls and shared partitions/grid.
The source CSV remained unchanged.

This smoke test establishes execution and accounting, not comparative
research performance. Live LLM-guided CSV execution has not been validated
by this smoke test. Reserved-test evaluation and promotion are not
performed. CSV search checkpoint/resume is not exposed by this wrapper.

## Bounded final evaluation of saved CSV searches

The final-evaluation command reads a saved CSV search report and freezes its
development-selected winner. It verifies the declared search grid, recorded
ranking, feature selections, fit accounting, source provenance, and reconstructed
partition fingerprints before starting a worker. Population results reuse the
existing search-record and lineage validators; random rankings must match their
completed, converged evaluations.

The worker trains the selected pipeline on development rows and evaluates it on
reserved test rows. Preprocessing is fitted through the existing training
pipeline using development data only. Evaluation runs in a separate process with
a finite timeout and termination/kill cleanup. No provider calls are made.

Example, using the unchanged CSV that produced the saved search:

    python -m scripts.demo_csv_final_evaluation --csv datasets/local/example.csv --search-report artifacts/evaluations/csv_search/SEARCH_ID.json --timeout 60

Receipts are saved under artifacts/evaluations/csv_final, keyed by the canonical
saved-search SHA-256. Exclusive receipt creation reserves an attempt before the
worker starts. Completed, failed, interrupted, or partially written receipts
block subsequent attempts with the same report in that directory. Successful
receipts record the selected pipeline, partition fingerprints, final metrics,
convergence, one completed final fit, zero provider calls, and promotion disabled.
Failed attempts record an error type without asserting that a fit completed.
Receipt updates use atomic replacement.

Repeat protection is scoped to an unchanged report and receipt directory.
Changing the report, deleting receipts, or using another directory can bypass
that scope. Content hashes and consistency checks do not authenticate reports
against deliberate rewriting. Keep receipts and freeze the experiment protocol
before evaluating research test partitions. Test results must not guide further
tuning of the same experiment. Leakage is not certified, and one held-out
evaluation does not establish generalization or an LLM advantage.

Validation includes source/partition changes, inconsistent selection, grid
identity, population records, independent snapshots, bounded worker cleanup,
failed receipts, repeat blocking, and concurrent reservations. A synthetic CLI
smoke completed two random-search fits and one final fit with zero provider calls.
It preserved the CSV and saved search and blocked a repeated final evaluation.
Its perfect synthetic scores are workflow evidence only.

## Measured-feedback LLM scheduling

The default scheduling policy remains legacy, preserving immediate proposal
requests and the existing evaluation order. The optional
after_measured_feedback policy waits for completed development measurements
before requesting proposals. It does not use reserved test metrics.

Enable it in the CSV command with --strategy llm_guided and
--llm-scheduling after_measured_feedback. The multidataset ablation command
accepts the same scheduling option and applies it only to its guided arm.
Random and mutation-only retain their existing search behavior and fit caps.
Saved CSV controls, guided results, benchmark variant metadata, generation
schedules, and checkpoints identify the selected policy.

The policy bounds proposal attempts by available parents, known remaining
provider calls, and available evaluation slots. Admitted unseen LLM proposals
receive evaluation priority. When another generation is available and the fit
budget permits, one evaluation slot is reserved for that later generation.
A non-terminal generation with only one fit left requests no new proposal.
The final generation can use its last fit for a direct proposal without
reserving a descendant slot. Failed or duplicate proposals release the
reservation when no unseen proposal was admitted.

Survivor selection remains based on measured performance and convergence.
A reservation creates an opportunity for descendants; it does not force LLM
ancestry or guarantee that a descendant is generated, evaluated, or wins.
Deadlines, evaluation failures, duplicates, and selection can still prevent
the opportunity from producing a completed descendant evaluation. A small
budget may finish initial evaluation without making any provider call.

Schedules record their decision inputs and evaluation allowances. Search-record
validation checks decisions against prior measured configurations, recorded
attempts, fit limits, and the declared policy. Checkpoints retain the policy.
Measured-feedback LLM checkpoints cannot be resumed as mutation-only searches;
LLM checkpoint resume remains unsupported. Provider-call accounting is recorded
separately by the bounded client. Record consistency does not authenticate
execution or prove that guidance caused a performance difference.

Validation includes feedback before proposals, evaluation priority, bounded
attempts, reservation release, direct proposals in the final generation,
an evaluated descendant of a selected proposal in a controlled mocked test,
unchanged legacy behavior, CLI/control forwarding, altered scheduling records,
real development-fit record/checkpoint validation, resume rejection, and
compatibility with CSV final-input verification. These tests make no live LLM
requests and do not establish research improvement.

## Proposal rejection diagnostics

GridBoundedBenchmarkClient records rejection_reason for failed calls:
provider_error, non_string_response, invalid_json, invalid_pipeline,
grid_identity_error, outside_grid, or request_schema_violation.

These categories describe the validation stage. They do not identify
every offending field or recover a rejected response from an older run.
Provider errors can include validation errors raised inside a provider
adapter before it returns a response.

The existing prompt_sha256 identifies the incoming prompt.
submitted_prompt_sha256 identifies the complete prompt passed to the
wrapped client, including benchmark instructions. A provider adapter
may append its own schema instructions afterward.

Raw response content and provider exception messages are not added to
call records. Response hashes and existing normalized provider metadata
remain available.

For outside_grid rejections, equal_grid_candidate_different_hash records
whether the decoded candidate compares equal to a declared candidate
despite having a different content hash. Tests reproduce this with
C=1 versus C=1.0. Proposal numeric canonicalization now maps equivalent numeric
representations to an existing declared grid member before returning
the proposal. Saved grid identities and historical records are unchanged.

The general proposal prompt now defers model-family choices to the
response schema and benchmark controls. It no longer conflicts with
mixed logistic-regression/random-forest search. Mixed benchmark
instructions use a real newline.

Prompt wording changed. Future experiments must retain code provenance
and submitted-prompt hashes and be distinguished from earlier pilots.
No performance improvement is established by these changes.

## Proposal numeric canonicalization

GridBoundedBenchmarkClient and ClassificationSpaceClient return the
declared grid representation for schema-valid, numerically equivalent
proposals. For example, C=1 maps to a declared C=1.0, and integral
forest parameters such as n_estimators=100.0 map to declared integers.

Matching requires equality with an existing complete grid configuration.
No rounding, string-to-number coercion, or off-grid repair is performed.
Invalid booleans, non-finite numbers, fractional integer parameters,
changed fixed controls, and off-grid values remain rejected.

Both the original candidate and canonical candidate must satisfy the
request schema. GridBoundedBenchmarkClient now enforces this check in
both logistic-only and mixed modes, including novelty exclusions.

Successful benchmark call records include:
- response_normalized: whether the response representation changed.
- response_sha256: the original wrapped-provider response hash.
- returned_response_sha256: the response returned to the caller.
- accepted_pipeline_sha256: the accepted canonical pipeline hash.

An already canonical response is returned unchanged, including its
formatting. Normalized responses contain an independent copy of the
declared grid member.

Existing pipeline IDs, saved search-space hashes, checkpoints, and
historical pilot results are not rewritten. This fixes a reproducible
numeric-format rejection case; it does not establish the cause of an
older rejected proposal or demonstrate better search performance.

## Web/System Evolution Integration

The Web/System implementation now integrates the research evolutionary engine.

The integration must preserve the following boundary:

```text
Web/System
    ↓
backend/integrations/evolution_search.py
    ↓
Research Evolution Engine
```

Web/System code may:

- resolve persisted dataset/pipeline/evaluation references
- call existing research search functions
- provide checkpoint callbacks
- persist validated checkpoints
- persist validated terminal records
- synchronize summary progress
- resume from existing checkpoints

Web/System code must not independently implement:

- mutation
- crossover
- survivor selection
- candidate ranking
- lineage generation
- search-space rules
- LLM proposal generation
- evolutionary stopping logic

These remain research-owned.

Current Web/System search strategy:

```text
mutation_only
```

Current Web/System task support:

```text
classification
```

LLM-guided search is intentionally not yet exposed through the product evolution
workflow. LLM and agent observability are introduced separately so reasoning,
proposal provenance, and model-call activity can be surfaced correctly.

## Evolution Artifacts

Research evolution artifacts are runtime records.

```text
artifacts/evolution/checkpoints/
artifacts/evolution/searches/
```

Checkpoints represent completed generations.

Search records represent terminal evolutionary searches.

Both are validated against research contracts before use.

Do not manually edit or overwrite these artifacts.

Checkpoint resume records and verifies the fingerprint of the exact SQL-resolved
Day 10 development data. The adapter must not introduce another held-out partition
or reassess feature roles through `prepare_classification_csv()`.

The Web/System browser verification completed three generations and six
evaluations with validation F1 Macro `0.7333` and Accuracy `0.7500`. This proves
workflow execution and accounting, not comparative research improvement, an LLM
advantage, final held-out performance, or model promotion. It made no LLM calls.

## Compact measured feedback

LLM-guided CSV search and benchmark commands support the explicit option
`--llm-feedback-format compact`. The default remains `legacy`.

Feedback format and proposal scheduling are separate controls. Combine
`--llm-scheduling after_measured_feedback` with
`--llm-feedback-format compact` to request proposals after measurements
are available and send those measurements in compact form.

Compact feedback stores selected pipeline configurations once and
references them by configuration identity. It preserves measured scores,
convergence status, best-converged selection, recent evidence, and total
measurement and failure counts. Shared fixed settings are stored once
when selected configurations share them.

Failure summaries omit raw messages and retain recognized error types.
An observed convergence warning for unscaled logistic regression may
produce a suggestion to consider standard scaling. This suggestion does
not guarantee improvement or change candidate eligibility.

Novelty checks still exclude the full known configuration set through
the response schema. Compact feedback reduces repeated prompt text in
the controlled regression fixture, but does not guarantee fewer provider
tokens, lower latency, or better search results. Providers may also
serialize the full response schema, so this option does not impose a
complete context-size bound.

Compact format is recorded in search controls, results, generation
history, and checkpoint state. Validators check consistency between
these fields; this is not cryptographic authentication of execution.
Resuming compact-feedback LLM checkpoints remains unsupported.

Regression coverage checks evidence preservation, prompt forwarding,
full-set novelty exclusions, invalid controls, record and checkpoint
consistency, and real-fit CSV final-input verification. These checks
establish integration behavior, not an LLM performance advantage.

## Request-schema rejection details

GridBoundedBenchmarkClient adds request_schema_diagnostics when a
provider response fails the request-specific schema after pipeline and
grid-membership validation.

The diagnostic records up to five top-level validation errors with
constraint keywords and sanitized instance paths. A truncation flag
indicates additional errors. It omits raw response values, schema values,
validation messages, and unknown property names.

A failed not/enum exclusion matching the proposal is classified as
excluded_known_configuration. Other failures are classified as
schema_constraint. This distinguishes a repeated known configuration
from other request constraints without weakening novelty checks.

Details describe the validator errors encountered; they are not a
complete explanation of nested anyOf or oneOf branch failures.
Earlier response hashes cannot reconstruct missing diagnostics.

Acceptance rules, numeric canonicalization, preflight exhaustion checks,
provider-call caps, and timeouts remain unchanged. Successful calls and
provider failures do not receive request-schema diagnostics.

Regression tests cover exclusions in both grid modes, equivalent numeric
duplicates, parameter paths, sensitive-content omission, bounded output,
and unchanged success and provider-failure behavior.

## Compact known-configuration context

Compact-feedback proposals include compact_known_configurations_v1:
a prompt view of up to 20 recent configurations supplied to the novelty
wrapper. This set can include evaluated, failed, and pending candidates.

When configurations share fixed settings, those settings appear once.
Each entry supplies its model and numeric scaler. Otherwise an entry
contains the full pipeline. Known, shown, and omitted counts are recorded.

Instructions explain that changing numeric spelling or JSON key order
does not create a new configuration, and that the model must return a
complete pipeline rather than the compact representation.

The response schema still excludes the full known set, including entries
omitted from the prompt view. Duplicate proposals remain rejected.
Provider-call caps and timeouts remain enforced; no automatic retry is
introduced. Legacy feedback behavior remains unchanged.

The additional context can increase prompt length. The 20-entry limit
does not impose a token bound on the full provider request or schema.
No reduction in duplicate proposals, latency, or search cost is claimed
without live experimental evidence.

This prompt revision must be distinguished from earlier compact-feedback
pilots using code provenance and submitted-prompt hashes.

Regression coverage checks configuration reconstruction, recent ordering,
omission counts, independent snapshots, invalid inputs, full exclusions,
timeout forwarding, and duplicate rejection with an exhausted call cap.

## Persistent development-study accounting

The optional benchmark controls --study-ledger and --study-batch connect
a run to a previously initialized finite study plan. Both controls must
be supplied together. A batch runs exactly one declared dataset with
the frozen seeds, provider settings, search controls, and resource caps.

scripts.initialize_llm_guidance_study initializes the current protocol:
iris, wine, and breast_cancer; joint seeds 101, 103, 107, 109, and 113;
16 candidate fits per strategy and two provider calls per guided case.
Each dataset batch reserves up to 240 fits and 10 generation calls.
The complete matrix reserves up to 720 fits and 30 generation calls.

Initialization requires a clean committed checkout, the context-amended
protocol, and the retained verified synthetic readiness receipt. It
records code/dependency provenance, Ollama identity and runtime metadata,
dataset fingerprints, development/validation/reserved partition evidence,
and shared search-space identity. Metadata requests and data preparation
perform no generation or model fits. The initializer rejects existing
planned case files in the normal benchmark artifact directory.

Before reserving a batch, the runner checks its frozen controls,
provenance, protocol/readiness hashes, provider runtime, and dataset
evidence. An existing reservation or outcome blocks batch execution.
Exclusive file creation allows only one concurrent claimant for a batch.
The provider identity/configuration/environment snapshot is checked again
before the underlying runner begins its search.

Reservations permanently consume the full planned batch caps. Completed
outcomes record actual counts separately, without refunding unused budget.
Failures and interruptions preserve the claim; actual consumption may
remain unknown. A hard interruption may leave only a started reservation.
Do not remove that claim or automatically rerun the batch.

Completed case files and the summary are saved beneath the ledger's
results directory. Failed runs retain any previously saved case files.
Recovery requires inspection and a documented protocol amendment; this
implementation does not resume partially executed dataset batches.

The ledger relies on retained, unmodified local files and use of the
configured runner. Deleting/copying the ledger, using a different root,
or running the ordinary benchmark command outside it can bypass this
accounting scope. It is not a global or tamper-proof execution service.
Hashes identify evidence; they do not authenticate user-edited files.

The optional Qwen tokenizer audit is separate from the search runtime.
OpenAI and Anthropic token audits remain future provider-specific work.
Portable Python file operations are used; hardware performance and exact
experiment reproducibility are not guaranteed across machines.

## Read-only development-study outcome reporting

After initialization, report the retained ledger with:

    python -m scripts.report_llm_guidance_study --ledger-root artifacts/evaluations/llm_guidance_development_v1 --output artifacts/evaluations/study_reports/development_v1_snapshot.json

The output must be outside the source ledger and must not already exist.
Use a new output filename for each snapshot. Reporting performs no provider
requests, model fits, initialization, retry, or resume.

Every planned dataset/seed remains visible, including unstarted batches,
reservations without outcomes, and cases missing from failed batches.
A reservation without an outcome does not establish that execution is
still running. Completed case files from partial batches are included
and explicitly labelled with the batch status.

Missing champions remain missing scores. Dataset comparisons show every
planned seed, usable/excluded counts and reasons, paired differences,
mean, sample standard deviation, and exact wins/ties/losses. The 0.005
practical reference is not an automatic acceptance or significance rule.

Permanent reserved caps, outcome-reported actual usage, and usage visible
in saved case files are separate. Unknown actual usage remains null;
recorded case counts may omit interrupted work and never refund budgets.

Case reports retain provider statuses, rejection reasons, available
response metadata, recorded call durations, and proposal participation.
Nonconvergence counts describe admitted completed LLM proposals.
The existing attribution validator supplies winner origin, LLM roots,
evaluated descendants, and work outside completed history. Ancestry is
descriptive provenance rather than evidence of causal benefit.

Inconsistent or malformed artifacts stop reporting. Completed outcomes
require matching per-case files, summary, and resource counts. Source
bytes and expected artifact inventories are checked for changes during
reporting. This detects observed changes; it is not a filesystem lock,
execution authentication, or protection against coordinated tampering.

## Day 12 Web/System Agent Observability

The Web/System platform now exposes recorded AI/search activity without
duplicating research execution logic.

```text
Search Artifact
→ Validation
→ LLM Attribution
→ Read-only Observability Projection
→ Authenticated API
→ Agent Activity UI
```

Observed search information includes guidance scheduling, compact/legacy feedback
mode, proposal attempts, admitted and duplicate/failed proposals, evaluation
outcomes, convergence, evaluated descendants, winner origin, and LLM ancestry.
The UI does not display hidden model reasoning. Lineage is recorded provenance,
not proof that LLM guidance caused improved performance. The evolution detail page
fetches agent activity after terminal state and does not poll unavailable activity
while a search is queued/running.

A separate research-study observability path exposes bounded provider and study
evidence:

```text
Study Ledger
→ build_study_report()
→ Read-only Study Projection
→ Authenticated Research API
→ Research Study UI
```

The study projection preserves recorded provider-call counts/durations, statuses,
rejection reasons, proposal participation, winner ancestry, permanent reservations,
known/unknown actual usage, saved-case accounting, and descriptive paired
comparisons. The smaller Web response excludes raw calls, metadata blobs, arbitrary
outcome evidence, paths, and secret configuration. Runtime describes the recorded
initialization snapshot, not which model currently serves requests.

Provider telemetry is intentionally not injected into ordinary evolution-run
observability because normal search records and bounded study artifacts are
different provenance domains. There is no second event log or provider registry.
Study reporting performs no initialization, generation, fitting, retry, or resume.

`LLM_GUIDANCE_STUDY_ROOT` defaults to
`artifacts/evaluations/llm_guidance_development_v1`. The configured study root can
validly be uninitialized. Missing study evidence is represented as unavailable
rather than synthesized. `reserved_without_outcome` does not prove active work;
reservations are never refunded. Missing scores are not imputed as zero.

Day 12A–12D implement the projections, authenticated APIs, Agent Activity panel,
and separate `/research/llm-guidance-study` page. Tests and browser checks use
isolated validated guided/study fixtures; mutation-only browser evidence comes
from a real completed platform run. Guided fixtures do not expand the platform's
`mutation_only` launch contract. Research ledgers and immutable platform artifacts
are not overwritten to create test evidence.

Day 12E closes integration through the full Web/System suite, relevant research
boundary tests, frontend lint/webpack production build, browser sanity, schema
checks, and documentation. No database migration was required for Day 12.

Closure verification passed: 158 Web/System tests; 79 research-boundary tests and
43 subtests; full backend/script compilation; frontend lint and webpack production
build; Alembic schema check; and diff checks. Browser sanity confirmed real
mutation-only results, validated guided activity, the actual missing-manifest
state, and an isolated valid study view. Refresh, terminal polling stop, and
mobile layouts passed for both observability surfaces; source ledger bytes stayed
unchanged.


## Day 13 Web/System Model Registry

The Web/System layer now includes a persistent model registry.

```text
Verified Search Record
        +
Verified Final Evaluation
        +
Verified Fitted Model Artifact
        +
Verified Model Link
        ↓
Registration Service
        ↓
RegisteredModel
        ↓
Authenticated Registry API
        ↓
Model Registry UI
```

Integrity properties:

- Research model-link contracts were not modified.
- Registration is verification-only, without model deserialization, training,
  final evaluation, artifact creation, or deployment.
- Registration retries are idempotent; conflicting persisted evidence is rejected.
- Validation and final-test metrics remain separate.
- Retired registry entries preserve artifact provenance.
- Registration does not imply deployment or scientific generalization.

A normal Web evolution run may legitimately be non-registrable when verified
final-model evidence has not been created by the research workflow. The UI shows
this expected `409` as unavailable evidence rather than a generic failure or an
assertion that a validation winner is ready to register.

Day 13A implements metadata persistence and migration `106de7888c18`; 13B verifies
existing research evidence; 13C exposes four authenticated project-scoped endpoints;
13D adds project registry records and evolution-detail lifecycle state. Day 13E
closes compilation, full Web/System regression, relevant research boundary tests,
frontend lint/webpack build, browser sanity, schema checks, and documentation.
No further migration is introduced after 13A.


Day 13E closure verification passed: 276 Web/System tests; 39 model-storage,
model-link, final-model, final-record, final-evaluation, and CSV final-evaluation
tests plus 28 subtests; backend/script compilation; frontend lint and webpack
production build; Alembic current/head/schema checks; and diff checks.
The current revision and sole head remain `106de7888c18`.

Final browser sanity verified project navigation, truthful empty state, separated
validation/final-test metrics, registered/retired/not-registered evolution state,
the real validation-only run's expected `409`, and retained retired provenance
after refresh. Desktop and mobile layouts passed. Successful registration and
retirement used isolated verified research artifacts through the real registry
API; only the compact fixture's evolution-result display used a controlled
response, because it lacks Web generation-summary fields. These fixtures do not
establish a new product final-evaluation execution path or a performance claim.

# Day 14 Web/System Project Reporting

The Web/System layer now provides project-level operational reporting and a main project dashboard.

The implementation is intentionally separate from research-study reporting.

```text
Operational Project State
        ↓
ProjectReport Projection
        ↓
Authenticated REST API
        ↓
Dashboard / JSON Export
```

## Reporting Sources

The projection reads persisted Web/System state from:

- datasets
- dataset versions
- experiments
- evolution runs
- registered models

It does not introduce a new reports table.

## Research Integrity

The reporting layer preserves the distinction between:

```text
development/validation evidence
        and
final held-out evaluation evidence
```

Evolution summaries therefore expose the best recorded validation F1 explicitly as validation evidence.

Registered models continue to expose:

- validation metrics
- final-test metrics

as separate fields.

The reporting layer must not reinterpret one as the other.

## Research Study Separation

The existing LLM-guidance study reporting workflow remains a separate provenance domain.

Project reports do not include:

- study comparison summaries
- provider-study telemetry
- LLM-guided win/loss statistics
- study attribution results

This prevents ordinary product reporting from being confused with controlled research evaluation.

## Dashboard

The project page now serves as the operational dashboard and presents:

- project status
- dataset counts
- experiment status counts
- evolution status counts
- best validation result
- model-registry status
- recent persisted activity
- interpretation limitations

The frontend uses actual backend report data and does not fabricate missing state.

## Export

The project report can be exported as JSON.

The export uses the same ProjectReport builder as the dashboard API and therefore preserves the same metric semantics and limitations.

JSON export does not include model binaries, filesystem paths, secrets, hidden reasoning, or research-study records.

## Important Limitations

The dashboard and exported project report are operational summaries.

They do not establish scientific generalization, model deployment readiness, or causal benefit from LLM guidance.

One final held-out evaluation remains recorded evidence for that model, not proof of broader generalization.


## Day 14E Closure Verification

Closure verification passed: 299 Web/System tests; 39 model-storage, model-link,
final-model, final-record, final-evaluation, and CSV final-evaluation tests plus
28 subtests; backend/script compilation; frontend lint and webpack production
build; Alembic current/head/schema checks; and diff checks. The sole migration
head and current revision remain `106de7888c18`; Day 14 adds no migration.

Final browser sanity used an existing completed project to verify the dashboard,
matching JSON download, interpretation limitations, retained settings, mobile
layout, and navigation to the real source evolution run. Earlier slice checks
covered isolated empty/populated projects, distinct validation/final-test metrics,
retired history, bounded newest-first lists, export ownership/authentication, and
usable settings during a controlled report failure. Isolated fixture records were
removed after verification. These checks verify product behavior, not scientific
generalization, deployment readiness, or causal LLM benefit.


## Web/System Runtime Integration

The research engine is executed through explicit Web/System integration adapters and background workers.

Experiment and evolution workers run independently from the FastAPI request process.

The Web/System queue layer provides:

- transactional job claiming
- duplicate-claim protection
- bounded retries
- stale-job recovery
- persisted execution status
- shared artifact storage

These mechanisms provide orchestration only.

They do not modify the research methodology, search space, evaluation logic, mutation strategy, or experimental contracts owned by the research engine.
