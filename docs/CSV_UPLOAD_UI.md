# CSV upload and setup page

The home page now provides CSV upload, target selection, task and metric review,
automatic or manual feature typing, and removal of the uploaded copy. This is
an advisory setup step: reviewing does not start training. A separate confirmed
Start search step now queues training; see CSV_SEARCH_UI.md. Final evaluation
and export remain CLI operations. No model provider is called by this page.

## Run on your Mac

In one terminal, from the repository root, keep the existing database settings
and start the API (the health routes require DATABASE_URL):

```bash
export DATABASE_URL="postgresql+psycopg://$(id -un)@/evomind_test?host=/tmp"
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd "$HOME/Downloads/EvoMind/frontend"
npm ci
APP_ORIGIN="http://127.0.0.1:3000" npm run dev -- --hostname 127.0.0.1 --port 3000
```

Open http://127.0.0.1:3000. Upload demo_inputs/classification.csv, select class
as the target and press Review setup. You should see classification, Macro-F1,
and the four numeric signal columns. Choose Classification explicitly to select
Accuracy instead; editing any setup control clears the old review until you
review again. Numeric targets may require an explicit task choice.

Use Review feature types for manual selection. When enabled after a review,
the checkboxes start from the suggested numeric features. Before a review,
they start empty. Empty manual selection means all features are categorical.
The target is always excluded from features.

## Connection and limits

The browser calls same-origin /api/datasets routes in Next.js. These forward
only upload/setup/delete to the configured FastAPI host. API_BASE_URL is a
server-only environment variable, defaults to http://127.0.0.1:8000 and may be
set before starting Next.js. No wildcard CORS setting is needed. Existing
backend endpoints and CLI behavior are unchanged.

Both the proxy and backend enforce the 10 MiB upload cap. The proxy also bounds
setup JSON to 1 MiB, validates UUIDs, blocks explicit cross-origin requests,
limits upstream waits to 30 seconds and does not forward backend traceback
bodies or structured validation inputs. These are request checks, not user
authentication. Both servers are for local single-user use on loopback only.
Authentication, ownership checks, total storage quotas and expiry are still
needed before public/shared deployment. Do not expose either port publicly.

The API status badge is a page-load snapshot; refresh to check it again.
Uploads stay on the API server until explicitly removed. Refresh resets the
form but does not remove uploads. Save the displayed dataset ID if you need to
delete later with the existing DELETE API. If a network timeout occurs after
publication, an uploaded copy can remain even when the form shows an error;
there are no automatic upload retries or automatic cleanup on page close.
The Remove uploaded copy control removes only that server CSV, not the original
local file or independent models/workflow outputs.

All column names, filenames and advice are rendered as React text. No raw CSV
rows are displayed. The layout uses system fonts, so building does not require
downloading Google fonts. No new npm dependency is introduced.

## Checks

```bash
cd frontend
npm ci
npm test
npm run lint
npm run build
```

The eight Node tests execute the production proxy helper with mocked upstream
responses: byte preservation, destination, UUID/origin checks, content type and
size caps including streamed input, setup forwarding, safe errors, and deletion.
They do not claim model performance or end-to-end browser coverage.


Search submission and status are now available after setup review. See
[CSV search UI](CSV_SEARCH_UI.md) for worker startup, confirmation and retry behavior.
