# Guided CSV regression workflow

One terminal command connects regression setup, search, reserved-test evaluation,
and model export. It reuses the existing target/task/metric menu, including RMSE
as the recommended regression metric. Classification search remains available
through `scripts/choose_csv_task.py`; this new complete workflow supports
regression only and rejects classification before any fits.

## Start

Run from the repository root, in a terminal that can read the CSV:

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/run_csv_workflow.py \
  --csv path/to/data.csv --run-dir artifacts/workflows/my-regression
```

If `--csv` is omitted, the command asks for its path. Select the target, review
the task and inferred feature types, and optionally type `metric` to choose MAE
or R-squared. Pressing Enter authorizes all three stages: search, one final-test
attempt, and a development-only export refit. Search defaults to mutation-only
with 12 attempts. Final evaluation and export each allow 60 seconds by default;
`--final-timeout` and `--export-timeout` set those separately at creation.

A new workflow requires an empty directory. It writes:

- `workflow.json`: checksummed saved settings and stage progress.
- `checkpoint.json`: regression search continuation, including fit/call budgets.
- `search.json`: the paused report, then the frozen completed report.
- `model.zip`: the exported development-only refit.

Lock files remain on disk intentionally; OS locks release when the process exits.
Never delete a lock file while a process may be using it. The final receipt stays
in the existing shared `artifacts/evaluations/csv_regression_final` directory,
so creating a new workflow does not create a new test-evaluation allowance.

## Pause and resume

Add `--pause-after 4` to a new command to pause after four search attempts. Resume
using only the same run directory (no repeated target, metric, provider or CSV):

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/run_csv_workflow.py \
  --run-dir artifacts/workflows/my-regression --resume
```

`--pause-after` can also pause a resumed search. Completed fits retain their
original lifetime budgets. The workflow verifies the CSV bytes, saved report,
receipt, exported model, runtime and implementation before continuing. Keep the
original code/environment until the run finishes. Moving the source CSV or
editing saved controls is not supported. Checksums detect accidental changes;
they do not authenticate artifacts from other people.

Recovery reuses completed stages. A completed final receipt must match the exact
frozen search; another search on the same holdout is rejected. Started or failed
final receipts remain consumed and must not be deleted to retry. If final receipt
publication completed before a crash, resume recovers it without scoring again.
A failed export can retry its development-only refit. If the bundle was already
published, resume verifies it and does not fit again. There is no exactly-once
promise for an interrupted development-only export before bundle publication.

## Continue a previous search

For a dataset whose holdout was already evaluated, use the exact original saved
search report. This can reuse its matching completed final receipt:

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/run_csv_workflow.py \
  --csv path/to/data.csv \
  --search-report artifacts/evaluations/csv_regression/SEARCH-ID.json \
  --run-dir artifacts/workflows/existing-regression
```

This skips setup/search, verifies the report, and continues final/export. Do not
create another search or change test seeds to obtain another score on an already
used experiment. A new search on an already claimed holdout stops at final
validation; no second test attempt is launched. Existing standalone models are
not overwritten; the workflow creates its own model in its new directory.

## Guided provider and prediction

New runs accept the setup command's provider options, for example
`--strategy llm_guided --provider ollama --model qwen2.5:3b --max-llm-calls 1`.
The provider must already be configured/running. Hosted credentials remain in
the environment; they are not saved in the workflow. Resume uses saved provider
settings and the existing regression checkpoint checks.

For predictions use the existing trusted-local-model command:

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/predict_csv_regression.py \
  --model artifacts/workflows/my-regression/model.zip \
  --csv path/to/new-features.csv --output artifacts/predictions/new.json \
  --trust-local-model
```

The exported artifact is a new development-only refit, not the fitted object
used for final scoring. Displayed test metrics belong to final evaluation; the
export does not rescore test data. Existing trust, source validation, holdout
claims, resource caps and no-overwrite rules remain in force. This regression command does not handle classification export, web uploads,
deployment or automatic external sharing. See the classification companion below.

## Validation

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_csv_guided_workflow.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_task_suggestion.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_csv_metric_selection.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test*regression*.py' -v
```

## Classification companion command

Classification now has its own complete command, documented in
[Guided CSV classification workflow](CSV_CLASSIFICATION_WORKFLOW.md).
Use `scripts/run_csv_classification_workflow.py` for classification. The
regression command and its per-fit checkpoint support remain unchanged.
