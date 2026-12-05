export type FinalState = {
  job_id: string; task: 'classification' | 'regression';
  status: 'not_started' | 'reserved' | 'completed' | 'failed' | 'timed_out' | 'blocked';
  score_scope: 'reserved_test'; actual_final_fit_evaluations: number | null;
  actual_model_calls: 0; model_exported: false; promotion_allowed: false;
  test_metrics: Record<string, number> | null;
};
export function finalStorageKey(jobId: string) { return `evomind.final-attempt.v1.${jobId}`; }
export function parseFinal(value: unknown, jobId: string, task: string): FinalState {
  const v = value as FinalState;
  if (!['classification', 'regression'].includes(task) || !v || v.job_id !== jobId || v.task !== task || v.score_scope !== 'reserved_test' ||
      !['not_started', 'reserved', 'completed', 'failed', 'timed_out', 'blocked'].includes(v.status) ||
      v.actual_model_calls !== 0 || v.model_exported !== false || v.promotion_allowed !== false) {
    throw new Error('Final status does not match this search. No new evaluation will be started.');
  }
  if (v.status === 'completed') {
    const keys = task === 'classification' ? ['accuracy', 'f1_macro'] : ['rmse', 'mae', 'r2'];
    if (v.actual_final_fit_evaluations !== 1 || !v.test_metrics ||
        Object.keys(v.test_metrics).sort().join() !== keys.sort().join() || keys.some(k => {
          const n = v.test_metrics![k];
          return typeof n !== 'number' || !Number.isFinite(n) ||
            (task === 'classification' ? n < 0 || n > 1 : k === 'r2' ? n > 1 : n < 0);
        })) throw new Error('Saved final metrics are invalid. Preserve the evaluation receipt.');
  } else if (v.test_metrics !== null || v.actual_final_fit_evaluations !== null) {
    throw new Error('Unexpected metrics in unfinished final evaluation.');
  }
  return v;
}
export function canStartFinal(state: FinalState | null, confirmed: boolean, attempted: boolean, busy: boolean) {
  return state?.status === 'not_started' && confirmed && !attempted && !busy;
}
