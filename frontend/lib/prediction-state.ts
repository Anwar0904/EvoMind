export type PredictionSchema = {job_id: string; task: string; model_id: string; bundle_sha256: string; feature_columns: string[]; target_column: string; max_rows: number; max_bytes: number};
export type Predictions = {job_id: string; task: string; model_id: string; bundle_sha256: string; row_count: number; predictions: (string | number | boolean)[]; classes?: (string | number | boolean)[]; probabilities?: number[][]; actual_fit_evaluations: 0; actual_model_calls: 0; test_rescored: false};
export function parseSchema(value: unknown, jobId: string, modelId: string, task: string, hash: string): PredictionSchema {
  const v = value as PredictionSchema;
  if (!v || v.job_id !== jobId || v.model_id !== modelId || v.task !== task || v.bundle_sha256 !== hash ||
      !Array.isArray(v.feature_columns) || !v.feature_columns.length || v.feature_columns.length > 255 ||
      v.feature_columns.some(n => typeof n !== 'string' || !n) || new Set(v.feature_columns).size !== v.feature_columns.length ||
      typeof v.target_column !== 'string' || v.feature_columns.includes(v.target_column) || v.max_rows !== 10000 || v.max_bytes !== 10485760)
    throw new Error('Input schema does not match the saved model.');
  return v;
}
export function parsePredictions(value: unknown, schema: PredictionSchema): Predictions {
  const v = value as Predictions;
  if (!v || v.job_id !== schema.job_id || v.model_id !== schema.model_id || v.task !== schema.task ||
      v.bundle_sha256 !== schema.bundle_sha256 || v.actual_fit_evaluations !== 0 || v.actual_model_calls !== 0 || v.test_rescored !== false ||
      !Number.isInteger(v.row_count) || v.row_count < 1 || v.row_count > schema.max_rows ||
      !Array.isArray(v.predictions) || v.predictions.length !== v.row_count)
    throw new Error('Prediction response does not match the saved model.');
  if (schema.task === 'classification') {
    if (!Array.isArray(v.classes) || v.classes.length < 2 || new Set(v.classes).size !== v.classes.length ||
        v.classes.some(c => !['string','number','boolean'].includes(typeof c) || (typeof c === 'number' && !Number.isFinite(c))) ||
        v.predictions.some(p => !v.classes!.includes(p)) || !Array.isArray(v.probabilities) || v.probabilities.length !== v.row_count ||
        v.probabilities.some(row => !Array.isArray(row) || row.length !== v.classes!.length || row.some(n => typeof n !== 'number' || !Number.isFinite(n) || n < 0 || n > 1) || Math.abs(row.reduce((a,b) => a+b,0)-1) > 1e-6))
      throw new Error('Invalid classification probabilities.');
  } else if (schema.task !== 'regression' || v.predictions.some(p => typeof p !== 'number' || !Number.isFinite(p))) {
    throw new Error('Invalid regression predictions.');
  }
  return v;
}
