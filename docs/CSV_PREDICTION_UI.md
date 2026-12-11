# Predict new CSV rows in EvoMind

Requires the previous model-export UI update. Under a completed export, the new
**Predict new rows** panel lists the model's required input columns. Select a
UTF-8 CSV containing exactly those columns (without the target), check the
confirmation, and click **Predict rows**. Column order may differ.

The preview shows the first 20 rows in input order. **Download predictions JSON**
includes every prediction and, for classification, the full probability matrix
and its class order. Probabilities are estimates, not measured accuracy.
The exported model is reused: zero training fits, zero LLM calls, no holdout
scoring. Classification and regression are supported on macOS/Linux.

## API

- GET /api/v1/searches/{job_id}/prediction-schema: validate the completed export
  and return feature names, target name, model identity, and upload limits.
- POST /api/v1/searches/{job_id}/predictions: raw text/csv with
  X-EvoMind-Predict-Confirmed: true. Only the server's saved export is loaded;
  clients cannot submit model files, filesystem paths, providers or commands.

Same-origin Next.js routes proxy these operations under /api/searches/.
Upload limit: 10 MiB. Row limit: 10000. Classification probability-cell limit:
1000000. JSON output limit: 32 MiB. Isolated inference has a 60-second timeout,
with a 90-second worker deadline and 120-second proxy deadline. A store-level
lock rejects concurrent inference with 409. Model snapshots are validated before
loading, and the existing runtime/checksum/schema checks remain in force.
Worker process groups are terminated at deadline or parent loss.

No automatic retry or prediction history is added. Temporary server files are
cleaned up on normal completion/failure; abrupt process termination may leave
system temporary files. Results stay in browser memory until refresh or input
change. Download them first. A manual retry can repeat inference but never fits
a model or consumes another final-test attempt. Search/export receipts remain
unchanged. This remains an unauthenticated loopback application for one trusted
local user, not public deployment.

## Install

Back up current code and merge this patch into the existing EvoMind root.
Restart the existing backend and frontend in their separate terminal tabs.
No new application dependency is added. Do not delete artifacts or receipts.

## Manual check

1. Open a completed export; confirm the required feature names are listed.
2. Upload a CSV with those columns and no target, then confirm prediction.
3. Check the result row count and download JSON.
4. Try a CSV with the target or a missing column: it should be rejected.
5. Check export remains completed and no new fit is recorded.

For the signal_a/signal_b/signal_c/signal_d demo model, a matching three-row
sample is included at demo_inputs/prediction_ui_example.csv. These are invented
inputs, not a labeled accuracy benchmark.

## Copy-paste installation on macOS

Download EvoMind-csv-prediction-ui-update.zip into Downloads. In a new Terminal
 tab run the following. It backs up code (not your dataset/model artifacts),
merges the patch, and checks the frontend.

```bash
bash <<'BASH'
set -e
cd "$HOME/Downloads/EvoMind"
PATCH="$HOME/Downloads/EvoMind-csv-prediction-ui-update.zip"
test -f "$PATCH" || { echo "Download the update ZIP first."; exit 1; }
test -f frontend/app/model-export.tsx || { echo "Install the model-export UI update first."; exit 1; }
BACKUP="$HOME/Downloads/EvoMind-before-prediction-$(date +%Y%m%d-%H%M%S).tar.gz"
tar --exclude=node_modules --exclude=.next --exclude=__pycache__ -czf "$BACKUP" backend frontend docs tests demo_inputs
unzip -o "$PATCH" -d .
cd frontend
npm test
npm run lint
echo "Installed. Backup: $BACKUP"
BASH
```

In the ORIGINAL backend terminal tab (the one showing Uvicorn logs), press
Control+C once and run:

```bash
cd "$HOME/Downloads/EvoMind" &&
export DATABASE_URL="postgresql+psycopg://$(id -un)@/evomind_test?host=/tmp" &&
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Leave the existing frontend terminal running. Its development server reloads the
changed frontend files. Refresh http://127.0.0.1:3000 and scroll below the saved
export to Predict new rows. Select demo_inputs/prediction_ui_example.csv for the
signal demo model. Do not start another server on a port already in use.

## Validation for this update

- Frontend: 36 tests passed; lint passed; production build and TypeScript passed.
- Backend: 2 integration test methods passed, exercising real classification and
  regression search/final/export/prediction, unchanged artifacts, invalid CSV,
  request limits, busy admission, startup failure, timeout, and corrupt bundles.
- Tests used temporary generated data and local runtime models. The user's
  existing model and reserved test were not used by these tests.
- No browser interaction test was completed in this environment.
