# CSV search results

Completed searches now load validation results automatically in the browser.
The selected model, selected validation metric and a candidate table are displayed.
Eligible candidates are sorted with the correct metric direction. Failed attempts
have no score; non-converged classification candidates are marked ineligible.
Repeated classification candidates across generations appear once.

GET /api/v1/searches/{job_id}/results reads the saved report only. It performs no
fits, reserved-test evaluation, model loading or export. The frontend forwards
GET /api/searches/{id}/results to that fixed endpoint. Responses are not cached.

The response contains job/dataset identity, target, task, strategy, metric,
direction, fit count, validation scope, best candidate and measured candidates.
Each candidate has a deterministic specification hash, model family, status,
eligibility, selected flag and validation metrics. Raw data, filesystem paths,
partition indices, exception details and full pipeline specifications are omitted.

Results require completed status (409 otherwise); unknown jobs return 404.
Missing, symlinked or inconsistent report records return a generic 503.
Reports are checked against saved job settings and existing engine validators.
This remains a trusted local, unauthenticated API; UUIDs are not access controls
and consistency checks do not authenticate files against malicious local changes.

A failed results fetch does not change completed job status. Retry loading results
only issues another GET. Refresh restores the saved job and reloads results.

These are model-selection validation scores, not unbiased test estimates.
Reserved-test evaluation and model export remain separate CLI steps.
Existing completed jobs are supported without rerunning searches.

Validation commands:

    python -m unittest discover -s tests -p 'test_csv_search_results.py' -v
    python -m unittest discover -s tests -p 'test_csv_search_api.py' -v
    cd frontend
    npm test
    npm run lint
    npm run build

Manual smoke: keep API, frontend and local worker running; refresh a completed
classification or regression job. Confirm selected model, score direction,
candidate count, reserved-test notice and restoration of the same job ID.
