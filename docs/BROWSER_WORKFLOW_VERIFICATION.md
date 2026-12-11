# Browser workflow verification

Date: 2026-12-11
Verified implementation: develop at 4ad2a33

## Classification
- Browser model export and ZIP download succeeded.
- Three CSV rows produced predictions matching the CLI results.
- Downloaded prediction JSON matched the browser.
- A CSV missing a required column was rejected.
- A subsequent valid CSV succeeded.

## Regression
- Synthetic energy dataset search completed with 12 fits.
- Selected model: gradient boosting regressor.
- Validation RMSE: 1.886.
- Reserved-test RMSE: 2.038937.
- Reserved-test MAE: 1.602945.
- Reserved-test R2: 0.918274.
- Model export and ZIP download succeeded.
- Two new rows produced predictions:
  - 18.51758536656161
  - 37.61057632357559
- Downloaded JSON matched the browser and exported model metadata.
- Prediction recorded zero training fits, zero LLM calls,
  and no reserved-test rescoring.

## Automated checks
- Frontend: 36 tests passed; lint passed before merge.
- Backend prediction API: 2 tests and 2 subtests passed.
- One TestClient dependency deprecation warning was reported.

## Scope
These checks verify the demonstrated workflows on demo data.
They do not establish real-world accuracy, an LLM benefit,
or production readiness.
An earlier price-data search correctly blocked final evaluation
because its holdout already had a receipt for another search.
Existing receipts were preserved.
