export type ExportState = {
  job_id: string; task: string; status: 'not_started' | 'reserved' | 'completed' | 'failed' | 'timed_out';
  actual_export_fit_evaluations: 1 | null; actual_model_calls: 0;
  training_scope: 'development_only'; test_rescored: false; refit_model_test_metrics: null;
  promotion_allowed: false; model_exported: boolean; model_id: string | null;
  size_bytes: number | null; bundle_sha256: string | null; download_url: string | null;
};
export function exportStorageKey(jobId: string) { return `evomind.export-attempt.v1.${jobId}`; }
export function parseExport(value: unknown, jobId: string, task: string): ExportState {
  const v = value as ExportState;
  if (!v || !['classification', 'regression'].includes(task) || v.job_id !== jobId || v.task !== task ||
      !['not_started', 'reserved', 'completed', 'failed', 'timed_out'].includes(v.status) ||
      v.actual_model_calls !== 0 || v.training_scope !== 'development_only' || v.test_rescored !== false ||
      v.refit_model_test_metrics !== null || v.promotion_allowed !== false)
    throw new Error('Export status does not match this search. Check saved export status.');
  if (v.status === 'completed') {
    if (v.actual_export_fit_evaluations !== 1 || v.model_exported !== true ||
        typeof v.model_id !== 'string' || !v.model_id || typeof v.bundle_sha256 !== 'string' ||
        !/^[a-f0-9]{64}$/.test(v.bundle_sha256) || !Number.isSafeInteger(v.size_bytes) ||
        v.size_bytes! <= 0 || v.size_bytes! > 257 * 1024 * 1024 ||
        v.download_url !== `/api/v1/searches/${jobId}/model-export/download`)
      throw new Error('Saved export metadata is invalid. Preserve the model and receipts.');
  } else if (v.actual_export_fit_evaluations !== null || v.model_exported !== false ||
      v.model_id !== null || v.size_bytes !== null || v.bundle_sha256 !== null || v.download_url !== null) {
    throw new Error('Unexpected artifact in unfinished export.');
  }
  return v;
}
export function canStartExport(state: ExportState | null, confirmed: boolean, attempted: boolean, busy: boolean) {
  return state?.status === 'not_started' && confirmed && !attempted && !busy;
}
