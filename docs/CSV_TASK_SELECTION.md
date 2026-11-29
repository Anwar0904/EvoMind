# Simple CSV setup

Requires the eight-family, regression and original task-selection patches.
This change updates the terminal workflow and reusable feature-type detection.
A web upload page and endpoint are not included in the source snapshot.

Run from the repository root:

    PYTHONPATH="$PWD" .venv/bin/python -B scripts/choose_csv_task.py --csv demo_inputs/classification.csv

1. Choose the target by column number or exact name.
2. For ambiguous targets only, choose Classification or Regression.
3. Review the displayed task/features and press Enter to start.

Type `task` at the final prompt to change the proposed task, or `cancel` to exit.
`run`, `RUN` and `start` also start training. Mistyped column numbers/names retry.
EOF or Ctrl-C during setup cancels without training.

Numeric features are inferred from nonempty finite numeric values. Text stays
categorical; leading-zero codes and columns named id or ending in _id stay
categorical. No feature is silently dropped. These are storage-type heuristics:
integer codes can still be categorical, and IDs may not be useful features.
For a semantic override use `--numeric-columns age income` (an empty list means
all categorical) and/or `--task classification` or `--task regression`.
The underlying task-specific validators still decide whether data is eligible.
Missing feature handling remains task-specific; no rows are silently repaired.

Repeated text targets suggest classification. Many distinct decimals suggest
regression. Integer and low-cardinality numeric targets require a task choice.
Suggestions cannot establish the user's prediction goal. The target remains
user-selected. Missing, constant and nonfinite targets are rejected.

Classification optimizes macro-F1 and also reports accuracy. Regression minimizes
RMSE and also reports MAE/R2. Configurable optimization metrics are not included.
Local mutation-only search is used with 12 fits by default; no LLM/API calls.
Reserved test evaluation is not performed during search.

Preview-based type advice reads the CSV before partitioning; it does not use
model scores. For strict research protocols, fix task and feature schema from
external metadata before creating a held-out split. Imputation/scaling are still
fit only on training data by the existing search implementations.

Validation: eight focused setup tests and one actual seven-fit regression run.
Local CSV-only validation bypassed unrelated database model imports because
SQLAlchemy was unavailable; the full web/backend integration suite was not run.

## Select a validation metric

See [CSV metric selection](CSV_METRIC_SELECTION.md) for the `--metric` option,
recommended defaults, interactive setup, and saved-report compatibility.

For regression setup followed by final evaluation and model export in one command,
see [Guided CSV regression workflow](CSV_GUIDED_WORKFLOW.md). The existing setup
command still performs search only; the complete workflow is an explicit opt-in.

Classification also has a complete opt-in command:
`scripts/run_csv_classification_workflow.py --csv path/to/data.csv --run-dir artifacts/workflows/my-classifier`.
See [Guided CSV classification workflow](CSV_CLASSIFICATION_WORKFLOW.md) for
final evaluation, model export, prediction and stage recovery.
