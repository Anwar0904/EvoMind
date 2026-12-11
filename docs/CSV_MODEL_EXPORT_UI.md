# CSV model export UI

After a completed classification or regression search, complete final evaluation.
The final-evaluation panel then displays **Export your model**. Check the separate
confirmation and click **Export model**. On completion, **Download model ZIP**
saves the bundle through the same-origin frontend proxy.

Export performs one additional fit on development rows (train + validation),
without rescoring the reserved test or calling an LLM. Prior final-test metrics
do not measure this refitted model. No prediction or deployment UI is added.
Existing backend accounting and receipt safeguards are unchanged.

## Apply this update

This patch is based on EvoMind-csv-model-export-ui-source.zip. It contains only
changed/new frontend and documentation files. Back up your existing project or
commit local changes before merging it. Copy the patch's frontend/ and docs/
contents into the matching folders at your existing EvoMind repository root.
Do not replace the entire project directory. Review overlapping local changes.
No dependency or backend change is required.

Restart the frontend from its frontend directory:

```sh
npm run dev -- --hostname 127.0.0.1 --port 3000
```

Keep the existing backend running at 127.0.0.1:8000, and keep the search worker
running for new searches. The API_BASE_URL and APP_ORIGIN configuration remains
unchanged. Both services remain for local single-user use.

## Recovery behavior

The page loads saved export status before enabling confirmation. It records an
attempt in browser storage before POST. Double clicks, a refresh, a lost response,
or a failed attempt do not trigger automatic resubmission. Use **Check saved
export status** to recover a completed bundle. If the browser recorded a request
but the server says not_started, inspect the API terminal; the UI deliberately
does not guess whether a new request is safe. Preserve all receipts and journals.

During export, final-status refresh and controls that forget/change the current
search are disabled. If browser storage is unavailable, export remains blocked.
The backend remains authoritative across browsers and concurrent requests.

## Download proxy

New routes:
- GET/POST /api/searches/[id]/model-export
- GET /api/searches/[id]/model-export/download

The proxy fixes the upstream path, validates UUID and Origin, and accepts only
exact {"confirmed":true} for export POST. It allows 120 seconds upstream.
Downloads require ZIP content type and a SHA-256 header, enforce a 257 MiB cap
while reading, and verify the bytes before returning an attachment with a fixed
filename, no-store and nosniff headers. Arbitrary upstream filenames, cookies and
error bodies are not forwarded. The bounded bundle is buffered in memory; this
is designed for the existing local application, not a concurrent public service.
Only load trusted serialized models with a compatible runtime.

## Verification performed

- `npm test`: 29 tests passed, including seven new export state/proxy tests.
- `npm run lint`: passed.
- `npm run build`: passed, including TypeScript and new route generation.
- Real backend fits, live provider calls and end-to-end exports were not run.
- Browser smoke test was prepared but could not run: Chromium was missing and
  the browser download returned HTTP 403. No browser success is claimed.

Optional browser smoke test: install Playwright in your test environment and
its Chromium browser, start the production frontend on port 3000, then run
`node scripts/export-ui-smoke.mjs` from frontend/. It mocks API responses and
never trains models. CHROMIUM_PATH can select an existing browser binary.
It covers both tasks, prerequisite gating, confirmation, busy controls,
lost-response recovery across refresh, the download link, and mobile overflow.

Manual check on an intended completed search:
1. Confirm export controls appear only after successful final evaluation.
2. Confirm Export model is disabled until its checkbox is checked.
3. Submit once and wait; use saved status if the response is lost.
4. Download the completed model ZIP. Compare `shasum -a 256 FILE.zip` with the
   displayed SHA-256. Downloading and checking status must not add fits.
5. Refresh: the saved completed export should return without another POST.
