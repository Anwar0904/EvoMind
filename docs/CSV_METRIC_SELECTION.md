# CSV validation metric selection

Choose the target column, review the suggested task and feature types, then press
Enter to search with the recommended metric. At the setup summary, type `metric`
to choose another objective. Type its exact name, or press Enter for the default.
Invalid names are re-prompted. `cancel` in the metric menu keeps the current choice.
Changing the task resets the metric to the new task's default.

| Task | CLI name | Direction | Default |
| --- | --- | --- | --- |
| Classification | `f1_macro` | Maximize | Yes |
| Classification | `accuracy` | Maximize | No |
| Regression | `rmse` | Minimize | Yes |
| Regression | `mae` | Minimize | No |
| Regression | `r2` | Maximize | No |

Macro-F1 gives each class equal weight. Accuracy is the fraction of correct
predictions. RMSE penalizes large errors more strongly; MAE measures average
absolute error. Both regression errors use the target's units. R² compares error
with a constant-mean baseline and may be negative. On the same validation rows,
RMSE and R² normally give the same ordering; changing to R² does not add training
information or guarantee a different winner.

## Commands

Interactive setup with a preselected metric:

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/choose_csv_task.py \
  --csv demo_inputs/regression.csv --metric mae
```

Direct regression:

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/demo_csv_regression.py \
  --csv demo_inputs/regression.csv --target price --numeric-columns area age \
  --metric mae --strategy mutation_only --max-evaluations 12
```

Direct classification:

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/demo_csv_search.py \
  --csv demo_inputs/classification.csv --target class \
  --numeric-columns signal_a signal_b signal_c signal_d \
  --metric accuracy --strategy mutation_only --max-evaluations 12
```

The API keyword is `selection_metric`. Omission preserves the previous default.
A metric belonging to the other task is rejected before fitting.

## Decisions and saved results

The selected metric controls ranking, survivor/parent selection, and the feedback
objective supplied to guided search. All previously supported validation metrics
are still measured and reported. Fit, call and time limits are unchanged.
Classification ties keep the existing stable ordering; regression ties use
canonical pipeline JSON. Test rows never select a metric or a winner.

Reports preserve the objective. Final evaluation validates the recorded objective,
ranking and winner, then measures the frozen winner on reserved test rows. It
cannot override the search metric. Regression export preserves the objective and
requires a matching final receipt. Prediction uses the exported fitted model;
it does not choose a score or fit again.

Existing classification reports with no metric field retain their Macro-F1
meaning. Existing regression reports retain their RMSE meaning. Existing model
bundles without objective metadata remain readable. Default classification
report shapes and research benchmark defaults remain unchanged; nondefault
search results/checkpoints carry an explicit `selection_metric` field.

A checkpoint cannot resume under a different objective. Repeat the same `--metric`
when resuming; omission means the default, not automatic recovery of the saved
choice. Regression checkpoints also verify implementation hashes, so checkpoints
created before this update must be finished with their original code. Keep
existing final receipts; this update is not a reason to rescore a used holdout.

This change covers CSV CLI/API search, with Accuracy as the alternative
classification objective. It does not change the independent research/discovery
protocols or add web upload integration.

## Validation

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_csv_metric_selection.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test*regression*.py' -v
```
