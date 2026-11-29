# Regression CSV search

Use an explicit task; numeric class labels do not automatically imply regression.

    PYTHONPATH="$PWD" .venv/bin/python -B scripts/demo_csv_search.py \
      --task regression --csv path/to/data.csv --target price \
      --numeric-columns area bedrooms --strategy mutation_only --max-evaluations 12

The existing classification default is unchanged. A separate CLI is also
available: scripts/demo_csv_regression.py (same arguments except --task).

## Supported families

Ridge, random forest regressor, extra trees regressor, gradient boosting
regressor, RBF SVR, k-nearest neighbors regressor, and decision tree regressor.
The versioned grid is seven_family_regression_grid_v1 (58 configurations).
Reference candidates come first, then up to two single-setting mutations from
each of the two best measured candidates. If no untested neighbor remains,
exploration samples another grid member. Random search uses the same grid and
reference-first budget. Candidates are evaluated at most once. Low fit budgets
or timeouts can prevent complete family coverage. Fixed tree seeds are 42.

## Data and scoring

CSV is bounded to 10 MiB, 100,000 rows and 256 columns. Select the target and
numeric feature columns explicitly. The target must be finite, numeric,
nonmissing and nonconstant. Other columns are categorical. Numeric missing
features use median imputation; categorical missing values use most-frequent
imputation and one-hot encoding. Preprocessing is fit on training rows only.

Split 20% of rows into a reserved test partition first, then 20% of development
rows into validation. These are random, unstratified splits for independent
rows, not a time-series or grouped-data evaluation. At least 20 source rows are
required. Repeated development feature rows, all-missing development columns,
exact numeric target copies, too-small splits, and constant train/validation
targets stop search. These checks do not certify absence of leakage.

Minimize validation RMSE by default; `--metric mae` minimizes MAE and
`--metric r2` maximizes R-squared. All three metrics are reported. RMSE/MAE are in target
units, so compare them only on the same dataset and split. R-squared may be
negative. Ties use canonical pipeline JSON for deterministic selection.
The test values never enter candidate fitting or scoring. Failed/timed-out
attempts consume fit budget and are logged. An all-failed search has no winner.
Each worker is a spawned process with a fit timeout; search has a shared
deadline. Run from a script (not a Python stdin heredoc) on macOS.

## Reports and limits

Reports include source SHA-256, split indices and controls, attempts, lineage,
ranking, code provenance and package versions. They are saved as finite JSON
under artifacts/evaluations/csv_regression, with exclusive creation and readback.
This is a new report mode; classification final-evaluation/checkpoint tools
must not be used to consume it.

Supported strategies: random, mutation_only and llm_guided. Guided search first
measures the seven reference families, then sends measured validation metrics
and unseen grid candidates to the provider. The provider selects an index; it
cannot invent executable code or leave the grid. This is measured-feedback pool
selection, not unconstrained pipeline generation. Duplicate fits are prevented.
Invalid responses, provider errors and timeouts are recorded and fall back to
mutation/exploration. The shared search deadline and fit/call caps still apply.
Call attempts that enter generate are counted even when they fail; this does not
prove a successful HTTP request. Worker startup failures are separately visible
as zero-call failed attempts. Do not infer provider success from call count alone.
No calls occur when the reference fits exhaust the budget or no fits succeed.

Use at least 8 fit slots to leave room after the seven references:

    PYTHONPATH="$PWD" .venv/bin/python -B scripts/choose_csv_task.py \
      --csv demo_inputs/regression.csv --strategy llm_guided \
      --provider ollama --model qwen2.5:3b --max-llm-calls 1

Ollama must be running with that model available. OpenAI and Anthropic use the
existing adapters and environment credentials with explicit --model. Hosted
usage may cost money. The CLI does not print/save credentials. Only candidate
specifications and measured validation metrics enter the guidance prompt; no
raw CSV values, column names or test metrics are included. Custom clients must
be pickleable for multiprocessing spawn. The hard deadline includes startup.

Deployment remains a separate feature.
Local regression model export and prediction are described below.
Reserved-test evaluation is available through the command below.
Nothing in this update enables automatic regression inference from a web CSV
upload; its caller must dispatch explicitly to run_csv_regression_search.

## Validation

    .venv/bin/python -m unittest discover -s tests -p 'test_csv_regression.py' -v

Guidance validation:

    .venv/bin/python -m unittest discover -s tests -p 'test_regression_guidance.py' -v

Tests use fake providers in real spawned processes; live hosted/local model
quality is not claimed. The original regression and setup tests also apply.


## Reserved-test evaluation

Finish all development selection first. This command fixes the saved winner,
refits its preprocessing and estimator on training plus validation rows, and
reports RMSE, MAE and R-squared on the original reserved test rows:

    PYTHONPATH="$PWD" .venv/bin/python -B scripts/demo_csv_regression_final.py \
      --csv demo_inputs/regression.csv \
      --search-report artifacts/evaluations/csv_regression/SEARCH_ID.json \
      --fit-timeout 60

Replace SEARCH_ID with the chosen saved search. No provider is called and no
search is rerun. The source report and CSV remain unchanged. Report/grid/ranking,
fit accounting, full CSV SHA-256, feature choices and regenerated partitions
must agree before worker startup. The search report must be a trusted local
artifact: consistency checks and hashes do not authenticate its origin.

Receipts are saved in artifacts/evaluations/csv_regression_final. An exclusive
claim is written before worker startup, keyed by CSV content, target and test
indices (independent of selected model). Completed, failed and interrupted
attempts all block another attempt in the same store. Keep this directory;
deleting it, copying data to another store, or changing the CSV bypasses this
local safeguard. It is not a global holdout registry. Do not use test scores to
choose among searches or tune candidates. After such use a fresh independent
test set is required.

A failed worker produces a failed receipt without test metrics. Constant test
targets are rejected because R-squared is undefined. A timeout bounds the
worker's response wait; process startup and cleanup can add overhead, as with
the existing regression search worker. Receipts include current package
versions and implementation hashes. Cross-version reproducibility is not
guaranteed. This command does not export a model or authorize deployment.

Validation:

    .venv/bin/python -m unittest discover -s tests -p 'test_regression_final.py' -v

## Save a model and predict new rows

After final evaluation, export a development-only refit of the SAME selected
pipeline. The final evaluator did not retain its fitted object: this is a new
fit linked to the completed receipt, not the exact previously evaluated object.
No test rows enter this fit, and no test scoring is repeated. Final metrics are
not claimed as measurements of this new serialized object.

    PYTHONPATH="$PWD" .venv/bin/python -B scripts/export_csv_regression_model.py \
      --csv demo_inputs/regression.csv \
      --search-report artifacts/evaluations/csv_regression/SEARCH_ID.json \
      --final-receipt artifacts/evaluations/csv_regression_final/HOLDOUT_ID.json \
      --output artifacts/models/regression/price.zip

Replace SEARCH_ID and HOLDOUT_ID with the matching saved files. Export checks
the completed receipt, report hash, winner, CSV bytes, regenerated splits,
training implementation hashes and recorded final-evaluation package versions.
It fits training+validation rows in a spawned worker (default 60-second budget),
roundtrips the model and compares development predictions before publication.
Existing model files are never overwritten; interrupted/failed exports do not
publish a new model. Temporary files can remain after a hard interpreter kill.
The source CSV, search report and final receipt are never modified.

Prediction CSVs must contain exactly the saved FEATURE columns, without the
target. Column order may differ; row order is preserved. For the synthetic
price example:

    area,age,district
    120,8,north
    180,3,south

Use the actual units and column names from your training data. Missing features
are imputed with stored training statistics; unseen categories use the stored
encoder's ignore behavior. No preprocessing is fitted during prediction.
Unknown/missing/duplicate columns, malformed rows, infinity and nonnumeric
numeric features are rejected. CSV bounds are 10 MiB and 100,000 rows.

    PYTHONPATH="$PWD" .venv/bin/python -B scripts/predict_csv_regression.py \
      --model artifacts/models/regression/price.zip \
      --csv path/to/new_features.csv \
      --output artifacts/predictions/price_predictions.json \
      --trust-local-model

The prediction JSON contains a numeric predictions list in source row order,
row count, target, model identity/checksum and input checksum. It does not
contain the input rows. Existing output files are not overwritten. Inference
uses a spawned worker with a configurable --timeout (default 60 seconds);
startup and cleanup overhead may extend wall time slightly.

Only load your own trusted locally produced model bundles. Joblib can execute
Python code when loaded. Checksums detect corruption but do not authenticate
an artifact or make downloaded models safe. The trust flag is explicit
acknowledgment, not a sandbox. Python and numpy/pandas/scipy/scikit-learn/joblib
versions must match the export runtime. Bundle checks run before deserialization.
Keep the original reports and receipt; their hashes link the model to its
evaluation history. Export does not grant production promotion or deployment.

    .venv/bin/python -m unittest discover -s tests -p 'test_regression_export.py' -v

## Checkpoint and resume

The regression API and both regression CLI entrypoints support opt-in local JSON
checkpoints for random, mutation-only and LLM-guided searches. Existing calls
without checkpoint options keep their original behavior.

Start a run and pause after four fit attempts:

    PYTHONPATH="$PWD" .venv/bin/python -B scripts/demo_csv_regression.py \
      --csv demo_inputs/regression.csv --target price \
      --numeric-columns area age --strategy mutation_only --max-evaluations 12 \
      --checkpoint artifacts/checkpoints/price-search.json --pause-after 4

Continue it with the same settings; remove the pause option to finish:

    PYTHONPATH="$PWD" .venv/bin/python -B scripts/demo_csv_regression.py \
      --csv demo_inputs/regression.csv --target price \
      --numeric-columns area age --strategy mutation_only --max-evaluations 12 \
      --checkpoint artifacts/checkpoints/price-search.json --resume

The interactive choose_csv_task.py accepts the same three checkpoint options.
Choose the same target and Regression on resume. These options are not
forwarded to the classification runner. The direct regression CLI above avoids
repeating interactive setup.

- A checkpoint preserves attempted candidates, outcomes, lineage, pending
  candidates, exploration order, RNG state and provider-attempt accounting.
  Clean pause/resume preserves the uninterrupted candidate sequence when
  results and provider responses are the same.
- Source CSV bytes, feature types, split settings, strategy, all original
  budgets, seeds, grid, runtime versions and relevant implementation files
  must match. Resume does not increase any budget. Downtime while paused does
  not consume active search time.
- Before starting each fit or provider selection, the checkpoint reserves
  the attempt and its full time allowance. A crash before the outcome is
  durably saved consumes that allowance. An unfinished fit is recorded as
  InterruptedFit and is never retried. This can consume a slot even if the
  process failed before actually fitting.
- An interrupted provider selection consumes a guidance-attempt slot.
  Entry into generate is unknown, so its model_calls is zero and
  call_count_unknown is true; uncertain_model_call_attempts reports these
  separately. Confirmed call counts are not a billing or HTTP-success audit.
- Checkpoints use atomic replacement, fsync and an OS advisory writer lock.
  The sibling .lock file is normal and remains after exit; the OS releases
  the lock. Do not delete it while a search is running. Use a local disk,
  not a network/shared filesystem. A killed parent may leave a worker alive;
  stop remaining old workers before resuming. Resume never dispatches that
  candidate again.
- A paused report has status paused and cannot be used for final evaluation
  or model export. A completed checkpoint can be resumed without extra fits
  or calls to recover a report. Existing reserved-test receipts are untouched.
- Checkpoints contain configuration, feature names, split indices and
  validation results, but no raw CSV rows, serialized clients or credentials.
  They are trusted local files: SHA-256 detects corruption, not forgery.
  Keep the file private and do not edit it or load untrusted checkpoints.

API additions to run_csv_regression_search: checkpoint_path, resume,
pause_after_evaluations and provider_identity. Guided checkpoint callers must
supply a stable non-secret provider_identity dictionary identifying the model
and generation settings (and endpoint where relevant). Only its hash is saved;
the CLI supplies provider/model/generation settings automatically. Credentials
must be supplied again through the usual provider setup and are not persisted.
Custom callers are responsible for accurately describing their client.

Validation:

    .venv/bin/python -m unittest discover -s tests -p 'test_regression_checkpoint.py' -v

## Select a validation metric

See [CSV metric selection](CSV_METRIC_SELECTION.md) for the `--metric` option,
recommended defaults, interactive setup, and saved-report compatibility.

## Guided complete workflow

Use `scripts/run_csv_workflow.py --csv path/to/data.csv --run-dir artifacts/workflows/my-run`
for interactive regression setup followed by search, final evaluation and model
export. Saved progress supports `--run-dir artifacts/workflows/my-run --resume`.
See [Guided CSV regression workflow](CSV_GUIDED_WORKFLOW.md) for existing-report
reuse, pause/resume, receipt protections and prediction commands.
