# CSV final evaluation API

This local macOS/Linux API explicitly evaluates the frozen winner of a completed
CSV search on its reserved test partition. It does not run a search, change the
winner, export a model, or authorize promotion. Browser controls are documented
in CSV_FINAL_EVALUATION_UI.md.

## Endpoints

- `GET /api/v1/searches/{job_id}/final-evaluation` reads status and validated final
  metrics. It never fits a model or reserves an attempt.
- `POST /api/v1/searches/{job_id}/final-evaluation` requires exactly
  `{"confirmed": true}`. Numbers and strings are not confirmation. Extra fields
  are rejected. No source, pipeline, metric, timeout, or receipt path is accepted.

POST is synchronous: allow up to 90 seconds for the isolated worker, including
startup and preparation. Its single final fit has a 60-second timeout. The
frontend final-evaluation proxy allows 120 seconds; other proxy operations retain
their shorter deadline. No additional queue worker is needed for final
evaluation. A completed search must already exist.

Responses have `Cache-Control: no-store`. They contain job ID, task, status,
`score_scope: reserved_test`, final metrics (only after validated completion),
final fit count (1 on completion, otherwise unknown/null), zero LLM calls,
`model_exported: false`, and `promotion_allowed: false`. A 200 response is a
status response: inspect `status`, not just the HTTP code.

Statuses: `not_started`, `reserved`, `completed`, `failed`, `timed_out`, `blocked`.
`reserved` can mean active or interrupted; it never authorizes another fit.
Concurrent POSTs return 409 while the API final-evaluation lock is held. Pending
searches return 409; unknown jobs return 404; invalid request bodies return 422;
inconsistent/unavailable artifacts return 503. Errors omit local paths and
submitted data. A completed classification receipt that did not converge is
not exposed as a valid final result and returns 503; preserve that receipt.

## Replay and receipt protection

The job ID is the API retry identity. Before process startup, an exclusive,
fsynced `final-attempt.json` journal reserves this job's attempt. Worker startup
failure, deadline expiry, or interruption does not permit a new fit. Repeating
POST reads the saved outcome. GET is the preferred recovery after a lost HTTP
response. The child process group is killed at the deadline; an stdin watchdog
kills it and its fit subprocess when the API parent disappears.

Existing CLI evaluators remain authoritative and reserve their own exclusive
receipt before fitting. The API uses the same absolute repository stores as the
guided workflows:

- Classification: `artifacts/evaluations/csv_final/<search-report-hash>.json`.
  The existing guarantee is one attempt per exact report in this receipt store.
- Regression: `artifacts/evaluations/csv_regression_final/<holdout-hash>.json`.
  This claim covers source bytes, target, and test indices, across different
  winners, feature choices, or validation seeds for the same holdout.

A matching, valid completed CLI receipt is reused without fitting. An existing
failed/started receipt, or a regression holdout claimed by another search,
blocks scoring. Corrupt and symlink artifacts fail closed. A valid completed
receipt also recovers an attempt whose API status publication was interrupted.
Search status and search report are never rewritten: their test-not-performed
field describes the development search, not this separate final evaluation.

Keep ALL receipts and attempt journals, including failed ones. These are local
filesystem safeguards, not a distributed exactly-once service or protection
against a user editing/deleting stores. Changing receipt stores, report content
(classification), source bytes, or test partitions can bypass their scope.
Do not use reserved-test scores to select or tune candidates, then score again.
No authentication is added; keep this development API bound to loopback.

## Manual check

Restart the backend after applying this patch. In a separate idle Terminal tab,
first inspect a completed job using GET. Replace JOB_ID with its real UUID:

```sh
curl --fail-with-body -sS http://127.0.0.1:8000/api/v1/searches/JOB_ID/final-evaluation
```

Only when you intend to consume the reserved test for that frozen winner:

```sh
curl --fail-with-body -sS --max-time 120 \
  -X POST http://127.0.0.1:8000/api/v1/searches/JOB_ID/final-evaluation \
  -H 'Content-Type: application/json' --data '{"confirmed":true}'
```

Then GET the same URL. If POST was interrupted, GET before doing anything else.
Never delete receipts to make a test pass. Final metrics are distinct from the
validation metrics that selected the model.

## Automated checks

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_csv_final_evaluation_api.py' -v
.venv/bin/python -B -m unittest discover -s tests -p 'test_csv_search_api.py' -v
.venv/bin/python -B -m unittest discover -s tests -p 'test_csv_search_results.py' -v
```

Tests use temporary receipt stores and generated CSVs, including real isolated
classification and regression final fits. They do not touch production receipts.
