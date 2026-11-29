# Local CSV upload and task setup API

This first web integration step provides upload, advisory setup and deletion.
It does not launch search, final evaluation, model export or provider calls.
The frontend remains the existing health page. Use the API through curl or a
future upload form; multipart/form-data is not supported by this endpoint.

## Run locally

Install requirements-web.txt in the existing virtual environment. Keep the
existing DATABASE_URL configuration required by backend.main's health routes.
From the repository root:

```bash
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

This API has no authentication or dataset ownership checks. Bind to loopback
for one local user; it is not ready for public or shared deployment. Random
IDs are identifiers, not access control. Authentication, ownership, storage
quotas, retention and reverse-proxy request limits are future integration work.

## Upload

```bash
curl --fail-with-body -X POST http://127.0.0.1:8000/api/v1/datasets \
  -H 'Content-Type: text/csv' \
  --data-binary @demo_inputs/classification.csv
```

The 201 response contains dataset_id, sha256 of original bytes, size_bytes,
row_count, columns and training_started=false. It does not expose a filesystem
path, original filename or raw data rows. Column names are returned verbatim;
any future browser view must render them as text, never HTML.

Uploads are streamed with a 10 MiB limit regardless of Content-Length. UTF-8
(and UTF-8 BOM), 2–256 unique nonempty headers, consistent row widths, at least
one row and at most 100000 rows are required. Null bytes and malformed quoting
are rejected. Invalid files and interrupted streams are cleaned up. A hard
process termination may leave a hidden .upload-* temporary file; remove these
only with the server stopped. Only complete validated files get dataset IDs.

Storage defaults to artifacts/uploads relative to the server working directory.
EVOMIND_UPLOAD_DIR can select another private server-owned directory. Submitted
filenames and filesystem paths are never used. Files persist across restarts
until explicitly deleted; no automatic expiry or total storage quota exists.

## Review setup

Substitute the returned UUID for DATASET_ID:

```bash
curl --fail-with-body -X POST \
  http://127.0.0.1:8000/api/v1/datasets/DATASET_ID/setup \
  -H 'Content-Type: application/json' \
  -d '{"target":"class","task":"classification","metric":"f1_macro"}'
```

Only target is required. Optional task, metric and numeric_columns let the user
review and override the same suggestions used by choose_csv_task.py. An empty
numeric_columns list marks all features categorical. Omitting it infers types.
Classification metrics: f1_macro (default), accuracy. Regression: rmse (default),
mae, r2. Numeric labels can remain ambiguous: task and metric are then null,
available_metrics is empty, and the user must choose a task. Supplying a metric
without a resolved task is rejected. Missing/constant/nonfinite targets and
nonfinite features are blocked. Unknown targets, duplicate/unknown numeric
columns and task-incompatible metrics receive 422.

Setup always returns requires_confirmation=true and training_started=false.
Suggestions do not certify search eligibility, leakage absence or model quality.
Full task-specific data/split checks still belong to search. Setup does not save
an approved configuration or authorize a later training job. No raw target
values are returned. The original CSV remains local to the API server.

## Delete

```bash
curl --fail-with-body -X DELETE \
  http://127.0.0.1:8000/api/v1/datasets/DATASET_ID
```

Returns 204; unknown or deleted IDs return 404. Invalid UUIDs return 422.
Deletion does not delete any independently generated workflow/model artifacts.

## Validation

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_csv_upload_api.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_task_suggestion.py' -v
```

Upload tests mount the production router in an isolated FastAPI app with a
temporary storage dependency. They require no PostgreSQL or model fitting.
The complete application still uses the existing database settings.
