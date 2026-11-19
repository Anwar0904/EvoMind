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

Minimize validation RMSE; report MAE and R-squared too. RMSE/MAE are in target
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

Supported strategies: random and mutation_only. Hosted/local LLM guidance,
checkpoint/resume, final-test evaluation, model export and deployment are not
implemented for regression in this version. No provider calls occur.
Nothing in this update enables automatic regression inference from a web CSV
upload; its caller must dispatch explicitly to run_csv_regression_search.

## Validation

    .venv/bin/python -m unittest discover -s tests -p 'test_csv_regression.py' -v
