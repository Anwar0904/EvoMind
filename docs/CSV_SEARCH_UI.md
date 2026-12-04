# CSV search in the browser

This adds an explicit Start search step after upload and setup review. The existing
CSV search API and its separate local worker must be running. macOS/Linux worker support is unchanged.

## Start locally

Run the API on 127.0.0.1:8000 using your existing database configuration.
In another terminal, from the repository root:

```bash
PYTHONPATH="$PWD" .venv/bin/python -B -m backend.jobs.search_worker
```

In a third terminal:

```bash
cd frontend
APP_ORIGIN="http://127.0.0.1:3000" npm run dev -- --hostname 127.0.0.1 --port 3000
```

Open http://127.0.0.1:3000. APP_ORIGIN must match the browser's exact origin.
API_BASE_URL defaults to http://127.0.0.1:8000 and stays server-side.
Keep this local unauthenticated application bound to loopback.

## Use

1. Upload a CSV, choose its target, and review setup. Review starts no training.
2. Select mutation or random search and 2–32 maximum fits (default 12).
3. Confirm the displayed task, metric and feature types, then click Start search.
4. The page polls status every three seconds after each response. Queued jobs
   need the separate worker. There is no live per-fit progress; counts appear
   after a report is saved. Limits are 30 seconds per fit and 180 seconds per
   search, excluding queue time.
5. Completion means a search report was saved, not that a model was exported.
   Reserved-test evaluation and export remain separate CLI operations.

No LLM calls are made. Only classification and regression are supported.

## Retry and recovery

The browser saves one exact submission in localStorage before sending it,
including dataset ID, source checksum, target and feature names, controls, and
request ID. CSV rows and model data are not stored in the browser. If storage
cannot be written, the page does not submit. This is per browser origin.

A refresh restores that record and checks status without submitting again.
Retry same request resends the saved ID and settings, so the API can return the
existing job. It never intentionally creates a new ID for an uncertain reply.
A status outage is not a search failure. Failed, timed-out and interrupted jobs
are displayed as terminal outcomes and do not automatically restart.

Setup and upload removal stay locked while a saved request is displayed.
Prepare another search clears the browser record after a terminal outcome.
Forget browser record is an explicit escape hatch with confirmation; it does not
cancel server work. Keep the job ID first. Starting another search after forgetting
an active or uncertain request can duplicate work. Separate tabs/devices can also
create distinct requests; this UI is not a global queue manager.

Refreshing or closing the page never cancels server work. Removing an original
upload later does not delete queued snapshots or reports. Server-side retention,
authentication, cancellation and downloads are not added here.

## Validation

```bash
cd frontend
npm test
npm run lint
npm run build
```

Tests cover proxy destinations/methods, configured origin, cross-origin rejection,
request preservation, safe failures, strict saved request validation, budget and
metric compatibility, and status identity/count checks. Manual/browser checks:
confirmation before training; changed setup requires confirmation; lost response
and refresh preserve request ID; queued/running/terminal states; narrow viewport.

Completed jobs now display validation results; see [CSV_SEARCH_RESULTS.md](CSV_SEARCH_RESULTS.md).
