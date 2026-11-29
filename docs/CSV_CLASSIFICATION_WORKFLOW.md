# Guided CSV classification workflow

Connect target/task/metric selection, classification search, one final evaluation,
and local model export with a terminal command. New rows can then be predicted
from the saved bundle. The regression command remains `scripts/run_csv_workflow.py`.

## New run

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/run_csv_classification_workflow.py \
  --csv demo_inputs/classification.csv \
  --run-dir artifacts/workflows/classification-guided
```

Omit `--csv` to be asked for its path. Choose the target by exact name or column
number, review inferred feature types and choose Classification when numeric
labels are ambiguous. Macro-F1 is the recommended default; type `metric` for
Accuracy. Enter starts search, final evaluation and export. The default search
budget is 12 fits; final evaluation and export each add a separate fit. Final
and export stages default to 60 seconds each; use `--final-timeout` and
`--export-timeout` at creation to change those limits.

Setup accepts existing provider options, for example `--strategy llm_guided
--provider ollama --model qwen2.5:3b --max-llm-calls 1`. The provider must already
be configured. Credentials remain in the environment; no live provider service
is needed for mutation-only or random search. Per-fit timeouts, search budget
and provider caps are still enforced by the existing search implementation.

The run directory must be empty. It stores checksummed `workflow.json`, frozen
`search.json` and immutable `model.zip`. The final receipt uses the existing
shared `artifacts/evaluations/csv_final` store. Classification's existing final
protection is **per exact saved report in this receipt store**, not a global
holdout registry. Do not change reports, seeds or receipt directories to obtain
another test score for tuning. This patch does not broaden that guarantee.

## Stop after search and recover stages

Add `--stop-after-search` to save the search and stop before using the test set.
Resume using saved inputs and controls:

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/run_csv_classification_workflow.py \
  --run-dir artifacts/workflows/classification-guided --resume
```

Resume verifies CSV bytes, implementation, runtime and artifact links. Keep the
source CSV, code and environment unchanged until completion. Finished search and
final stages are reused. A completed matching bundle is verified and reused.
Started/failed final receipts stay consumed; do not delete them to retry. Export
failure can retry a development-only refit, which never rescores test rows.

This command supports **stage recovery**, not per-fit classification checkpoint
continuation. `--pause-after` and `--checkpoint` are rejected. If the process dies
during search before its completed report is saved, resume stops rather than
silently repeating fits or resetting budgets. If the completed report was saved
before interruption, it is recovered without searching again. A stop before any
fits can also be resumed. Do not treat an interrupted run as a completed study.

Concurrent writers for one run directory are rejected with an OS lock. Leave the
lock file in place; OS ownership is released on process exit. Checksums detect
accidental changes, not maliciously forged local artifacts.

## Continue a saved search

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/run_csv_classification_workflow.py \
  --csv demo_inputs/classification.csv \
  --search-report artifacts/evaluations/csv_search/SEARCH-ID.json \
  --run-dir artifacts/workflows/existing-classification
```

Only completed searches with a valid, converged winner can proceed. Newly created
classification final receipts record runtime and parser/builder/schema hashes.
Export requires these matching fields and a converged final fit. Older receipts
remain readable by their existing tools, but lack the provenance required by
this new exporter. If one already exists, export stops without a second test
attempt. Do not delete an old receipt or create a modified search to bypass it.

## Export or predict independently

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/export_csv_classification_model.py \
  --csv demo_inputs/classification.csv \
  --search-report artifacts/workflows/classification-guided/search.json \
  --final-receipt artifacts/evaluations/csv_final/RECEIPT-ID.json \
  --output artifacts/models/classification/model.zip

PYTHONPATH="$PWD" .venv/bin/python -B scripts/predict_csv_classification.py \
  --model artifacts/workflows/classification-guided/model.zip \
  --csv path/to/new-features.csv \
  --output artifacts/predictions/classification-new.json \
  --trust-local-model
```

Prediction CSV must contain exactly the saved feature names, without the target;
column order can differ. Missing feature values use the training-fitted imputers,
and unknown categorical values use the saved encoder. Output preserves row order
and includes `classes`, `predictions`, and `probabilities`; probability columns
follow the `classes` list. These probabilities are not a calibration guarantee.

Bundles use executable joblib serialization. Only load your own trusted local
models with `--trust-local-model`. Integrity/runtime/schema checks run before
loading, and prediction runs inside a bounded process. Numeric probabilities
must be finite, within [0, 1], and sum to one. Outputs are never overwritten.

Export refits only development rows (train + validation). The exported model is
not the fitted object that produced the final test score. `test_rescored` is
false and `refit_model_test_metrics` is null. A serialization roundtrip checks
predictions and probabilities on development rows. No deployment or web upload
integration is added.

## Validation

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_csv_classification_workflow.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_csv_final*.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_csv_guided_workflow.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_task_suggestion.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_csv_metric_selection.py' -v
```
