# Local CSV search API

This release supports macOS and Linux. Windows search submission returns 503;
the worker exits without starting jobs. Existing CLI search features are unchanged.

This adds confirmed search submission and status polling for uploaded CSVs.
The existing web page still performs upload and advisory setup only. It does
not yet have a Start search button. Use the API commands below for this release.

## Start the API and worker

Use the normal API startup command with your existing DATABASE_URL. In a
separate terminal, from the repository root, run:

```sh
PYTHONPATH="$PWD" .venv/bin/python -B -m backend.jobs.search_worker
```

Keep this worker running. Without it, accepted jobs stay queued; HTTP 202 does
not mean training has started. One consumer holds an OS lock per queue, so a
second worker exits without fitting. API processes may share this local queue.
`--once` processes at most one queued job and exits. The worker needs the same
Python dependencies and code as the API, including requirements-ai.txt.

EVOMIND_SEARCH_DIR defaults to artifacts/search_jobs. Configure the same
absolute directory for the API and worker if overriding it. Uploads remain in
EVOMIND_UPLOAD_DIR (default artifacts/uploads). Both directories must be private
and writable by the local user. No database migration is required.

## Submit and poll

First upload a CSV with POST /api/v1/datasets, then review its setup using
POST /api/v1/datasets/{dataset_id}/setup. Retain the upload response SHA-256.
Generate one UUID per intended search and keep it for retries:

```sh
.venv/bin/python -c 'from uuid import uuid4; print(uuid4())'
```

POST /api/v1/datasets/{dataset_id}/searches with application/json:

```json
{
  "request_id": "00000000-0000-4000-8000-000000000001",
  "confirmed": true,
  "source_sha256": "REPLACE_WITH_UPLOAD_RESPONSE_SHA256",
  "target": "class",
  "task": "classification",
  "metric": "f1_macro",
  "numeric_columns": ["signal_a", "signal_b", "signal_c", "signal_d"],
  "strategy": "mutation_only",
  "max_evaluations": 12,
  "fit_timeout": 30,
  "search_timeout": 180
}
```

For regression select task regression, target price, metric rmse/mae/r2 and
numeric columns area/age for the existing demo. Classification metrics are
f1_macro/accuracy. Task, metric, feature types, confirmation and source hash
are explicit; the search API never infers task from numeric target labels.
The endpoint revalidates development eligibility before accepting a job.
Advisory setup is not a persisted authorization token: the explicit request is
the confirmation. Unknown fields and incompatible controls are rejected.

The response is HTTP 202 with job_id and status queued. Poll:

```sh
curl --fail-with-body -sS http://127.0.0.1:8000/api/v1/searches/JOB_ID
```

Statuses: queued, running, completed, failed, timed_out, interrupted. Status
returns counts only when a valid complete report exists. An unknown fit count
is null, never zero. Provider calls are always zero in this version because
only random and mutation_only are allowed. There is no live per-fit progress.
The worker prints job ID and terminal status. Complete reports are saved under
artifacts/search_jobs/JOB_ID/report.json and include the existing search schema,
code provenance and package versions. The private source.csv snapshot remains
with the job; deleting the uploaded copy does not delete this snapshot.

## Budgets and recovery

- 2–32 fit attempts, 1–60 seconds per fit, 1–600 seconds overall execution.
- Defaults: 12 fits, 30 seconds per fit, 180 seconds overall execution.
- At most four queued/running jobs per local store; one search executes at a time.
- Queue waiting and HTTP validation time are not execution time. The worker's
  outer deadline includes subprocess startup, engine preparation and report
  writing. Process termination and status publication add a small cleanup overhead.
- Existing engine fit accounting and fixed split/seed defaults apply. A low fit
  budget may not cover every family. No provider requests, test evaluation,
  model export or deployment occur.
- Retrying an identical request_id returns the existing job, even if the upload
  was removed. Reusing it with different settings/dataset returns 409. A new ID
  intentionally creates a new search. Terminal jobs never restart automatically.
- A private CSV snapshot protects queued jobs from upload deletion/change.
  Its hash is checked again inside the search subprocess.
- After a consumer crash, its pipe closes and the child watchdog terminates the
  search process tree. On consumer restart, old running jobs become interrupted;
  queued jobs can still execute. Until restart an interrupted job may display
  running. Preserve reports even if status publication was interrupted; this
  release does not recover a completed report into completed status or resume fits.
- OS locks and atomic replacement are for a local filesystem, not a network
  filesystem or distributed queue. Status/report files are trusted local state,
  not signed records. Keep the queue private; do not manually edit it.

This API is for local use on 127.0.0.1. It has no authentication, ownership checks,
per-user quotas, expiration, cancellation or automatic cleanup. UUIDs are not
access control. Retained snapshots/reports use disk until manually archived or
removed while the worker is stopped. It is not a public multiuser service.
The frontend origin guard is separate; APP_ORIGIN should match the browser
origin when Next.js internally reconstructs a different request URL.

## Validation

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_csv_search_api.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_csv_upload_api.py' -v
```

Tests run real isolated classification and regression searches and cover
idempotency, source changes, eligibility, controls, queue limits, OS locks,
worker startup failure, timeout, interrupted jobs, and parent-pipe EOF cleanup.
No live LLM quality or production/multiuser readiness is claimed.
