# Final evaluation in the CSV search UI

After a search completes, its validation leaderboard is followed by a separate
**Final evaluation · Reserved test** panel. The panel GETs saved final status on
mount and on **Check saved final status**. Refreshing never sends a POST.
Existing completed API/CLI receipts appear immediately, including all available
classification (Accuracy/Macro-F1) or regression (RMSE/MAE/R²) test metrics.

A start control appears only after a validated `not_started` response. Its
checkbox is unchecked by default and refers to the frozen winning model. The
button sends exactly `{"confirmed":true}` to the same job's endpoint. There is
no pipeline, metric, source, or receipt selection in this step. Validation scores
remain visibly separate from reserved-test scores. Model export stays in CLI.

## Confirmation and interrupted responses

The UI writes `evomind.final-attempt.v1.<job-id>` to localStorage before POST.
If storage is unavailable, it will not submit. While submitting, duplicate
clicks and parent prepare/forget controls are disabled. A marker from another
tab is checked again before sending. The backend receipt/journal is the final
concurrency guard, including cross-tab races.

After refresh, timeout, or a lost response, use **Check saved final status**.
This button only GETs; there is no automatic POST retry. A browser attempt marker
plus server `not_started` deliberately remains blocked: inspect server logs and
saved artifacts rather than clearing markers or receipts to force another fit.
The marker contains no dataset values or metrics. Preparing another search or
forgetting the search record does not remove final-attempt markers or receipts.

`reserved` may mean running or interrupted. `failed`, `timed_out`, and `blocked`
also provide no start button. Malformed responses, mismatched job/task identities,
nonfinite metrics, or unexpected fit accounting fail closed. Closing the page
does not cancel server work. No claim of a completed evaluation is made until a
validated completed response is received.

## Proxy and runtime

`/api/searches/[id]/final-evaluation` supports GET and POST through the fixed
server API destination. It preserves the existing origin check, UUID validation,
body size cap, no-store responses, and no forwarding of browser credentials.
POST also validates the exact confirmation object before upstream work.

The final POST proxy deadline is 120 seconds (other operations retain 30 seconds).
The browser deadline is 135 seconds; the route declares maxDuration 150 seconds.
These accommodate the API's 90-second isolated worker. Deployment providers can
impose their own limits; this milestone targets the local Node server. A shorter
hosting deadline requires GET recovery, not a repeated evaluation request.

Run the frontend with a plain URL, not a Markdown link:

```sh
cd frontend
APP_ORIGIN="http://127.0.0.1:3000" npm run dev -- --hostname 127.0.0.1 --port 3000
```

Keep the API on port 8000 running. No additional final-evaluation worker is
required. The existing search worker is still required to run new searches.

## Verification

```sh
cd frontend
npm test
npm run lint
npm run build
```

Tests cover confirmation gates, replay state, response identity, metric bounds,
fixed destinations, GET read-only behavior, deadlines, errors, and no proxy retry.

Manual checks:
1. Refresh an existing completed search with a final receipt. Confirm saved
   reserved-test metrics appear and no final POST occurs.
2. On a separate disposable demo search, verify the final button needs explicit
   confirmation. Submit once and inspect the final result.
3. Refresh and use Check saved final status. Confirm no extra fit starts.
4. If a response is lost or status is reserved/failed/blocked, verify that only
   status checking remains available. Never delete backend receipts for a test.
