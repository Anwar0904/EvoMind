export type SearchSetup = { target: string; task: 'classification' | 'regression' | null; metric: string | null; numeric_columns: string[] };
export type Submission = { dataset_id: string; settings: {
  request_id: string; confirmed: true; source_sha256: string; target: string;
  task: string; metric: string; numeric_columns: string[]; strategy: string;
  max_evaluations: number; fit_timeout: number; search_timeout: number;
} };
export type Job = { job_id: string; dataset_id: string; status: string; detail: string;
  actual_fit_evaluations: number | null; actual_model_calls: number; reserved_test_evaluation: string };
export const storageKey = 'evomind.search.v1';
export const terminal = (status: string) => ['completed', 'failed', 'timed_out', 'interrupted'].includes(status);
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
export function makeSubmission(dataset: { dataset_id: string; sha256: string }, setup: SearchSetup, strategy: string, fits: number, id: string): Submission {
  if (!setup.task || !setup.metric || !setup.target || !Number.isInteger(fits) || fits < 2 || fits > 32 || !['random', 'mutation_only'].includes(strategy)) throw new Error('Review your setup and choose 2–32 fits.');
  return parseSubmission(JSON.stringify({ dataset_id: dataset.dataset_id, settings: {
    request_id: id, confirmed: true, source_sha256: dataset.sha256, target: setup.target,
    task: setup.task, metric: setup.metric, numeric_columns: [...setup.numeric_columns],
    strategy, max_evaluations: fits, fit_timeout: 30, search_timeout: 180,
  } }));
}
export function parseSubmission(raw: string): Submission {
  const value = JSON.parse(raw);
  const s = value?.settings;
  if (!uuid.test(value?.dataset_id) || !s || !uuid.test(s.request_id) || s.confirmed !== true ||
      !/^[0-9a-f]{64}$/.test(s.source_sha256) || typeof s.target !== 'string' || !s.target ||
      !['random', 'mutation_only'].includes(s.strategy) || !Number.isInteger(s.max_evaluations) || s.max_evaluations < 2 || s.max_evaluations > 32 ||
      s.fit_timeout !== 30 || s.search_timeout !== 180 || !Array.isArray(s.numeric_columns) || !s.numeric_columns.every((n: unknown) => typeof n === 'string') ||
      !(s.task === 'classification' ? ['accuracy', 'f1_macro'] : s.task === 'regression' ? ['rmse', 'mae', 'r2'] : []).includes(s.metric)) throw new Error('Saved search is unreadable. Keep its job ID if available; clearing this browser record does not stop server work.');
  return value;
}
export function parseJob(value: Job, submission: Submission): Job {
  if (!value || value.job_id !== submission.settings.request_id || value.dataset_id !== submission.dataset_id ||
      !['queued', 'running', 'completed', 'failed', 'timed_out', 'interrupted'].includes(value.status) ||
      typeof value.detail !== 'string' || value.actual_model_calls !== 0 || value.reserved_test_evaluation !== 'not_performed' ||
      !(value.actual_fit_evaluations === null || (Number.isInteger(value.actual_fit_evaluations) && value.actual_fit_evaluations >= 0 && value.actual_fit_evaluations <= submission.settings.max_evaluations))) throw new Error('Unexpected status response. Keep this request and check again.');
  return value;
}
