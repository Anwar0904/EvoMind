# Local CSV model export API

After a completed search and valid completed final-evaluation receipt, explicitly
confirm a development-only refit to create a downloadable model bundle. This API
uses the existing classification/regression exporters and their serialization
roundtrip checks. Browser export controls are documented in CSV_MODEL_EXPORT_UI.md.

## Endpoints

All paths below are relative to `/api/v1/searches/{job_id}`.

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/model-export` | Validate prerequisites and read saved export status; never fit. |
| POST | `/model-export` | Accept exactly `{"confirmed":true}` and reserve one export attempt. |
| GET | `/model-export/download` | Validate and download a completed bundle; never fit or deserialize it. |

Use a UUID search ID. Unknown jobs return 404, invalid request bodies/IDs return
422, unavailable prerequisites or a busy export lock return 409, and corrupt or
inconsistent artifacts return a sanitized 503. Successful responses are
`Cache-Control: no-store`. POST requires macOS/Linux and may take up to 90 seconds;
allow at least 120 seconds in the client. The isolated fit timeout is 60 seconds.

## Meaning of export

Export performs **one additional fit on development rows** (training plus
validation), using the frozen selected pipeline. It never scores the reserved
test, changes the winning pipeline, or calls an LLM. The prior final-test scores
belong to final evaluation; they do not measure this new fitted artifact.
Existing search/final receipts and their `model_exported: false` flags remain
historical records of those operations. Use `/model-export` for export status;
the browser reads this status separately from final evaluation.

Completed status includes `actual_export_fit_evaluations: 1`,
`actual_model_calls: 0`, `training_scope: "development_only"`,
`test_rescored: false`, `refit_model_test_metrics: null`,
`promotion_allowed: false`, `model_exported: true`, model ID, ZIP size, SHA-256,
and an API-relative download URL. Before successful publication the fit count is
unknown (`null`), including after worker failure; it must not be interpreted as zero.

The bundle contains metadata and the existing inner model ZIP. Its metadata binds
it to the source CSV, selected pipeline, source report and final receipt. Download
returns `application/zip`, an attachment filename, `X-Content-Type-Options:
nosniff`, and `X-Artifact-SHA256`. That hash verifies bytes, not authorship.

## Persistence and retry behavior

A per-store `.api-export.lock` admits one export at a time. Before starting the
worker, the API exclusively creates `export-attempt.json` inside the job directory.
The bundle is published exclusively as `model-export.zip`; existing output is
never overwritten. Both are server-owned paths, never request arguments.

Status values are `not_started`, `reserved`, `completed`, `failed`, or `timed_out`.
Repeated confirmed POSTs return saved state without another fit. A valid published
bundle can be recovered even when the worker/API stopped before updating the
journal. An interrupted reservation without a valid bundle is not retried.
A client disconnect or timeout does not prove work stopped: use GET to inspect
saved state. Preserve journals, source snapshots, reports and receipts. Do not
delete them to force another attempt. Invalid artifacts fail closed.

Workers run in isolated process groups; deadline expiry or loss of the API parent
terminates the group. Temporary files may remain after abrupt termination.

## Local security boundary

This follows the existing unauthenticated loopback API model. Bind to 127.0.0.1;
network deployment needs authentication/authorization and resource controls.
The job and receipt stores are private trusted local storage, not directories
writable by untrusted co-tenants. Symlinked jobs, journals and bundle files are
rejected. Downloads are bounded to 257 MiB and inspect bundle contents without
loading joblib. There is no model upload, prediction or promotion endpoint here.
Only load your own trusted bundles: joblib deserialization can execute code.
Retain a compatible runtime and original source/report/receipt to validate status
and downloads. Integrity checks do not make attacker-controlled models safe.

## Manual check

Keep the backend running in its own terminal. In an idle terminal, replace JOB
with a completed search UUID whose final evaluation is already complete:

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/api/v1/searches/JOB/model-export
```

Only when you intend the additional development fit, submit confirmation once:

```bash
curl --fail-with-body -sS --max-time 120 \
  -X POST http://127.0.0.1:8000/api/v1/searches/JOB/model-export \
  -H 'Content-Type: application/json' --data '{"confirmed":true}'
```

Use GET to check saved status. After `completed`, download to a new filename:

```bash
curl --fail-with-body -sS \
  http://127.0.0.1:8000/api/v1/searches/JOB/model-export/download \
  --output evomind-model.zip
shasum -a 256 evomind-model.zip
```

Compare the digest with `bundle_sha256`. This does not repeat final evaluation.

## Automated checks

`python -B -m unittest discover -s tests -p 'test_csv_model_export_api.py' -v`
exercises real classification/regression exports, exact downloaded bytes, replay,
interrupted publication recovery, invalid confirmation, busy admission, missing
prerequisites, corrupt/symlinked artifacts, changed source/receipt, timeout and
worker startup failure. Existing search/final/results suites remain relevant.
