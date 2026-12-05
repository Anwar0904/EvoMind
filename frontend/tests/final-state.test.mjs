import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import ts from 'typescript';
const source = readFileSync(new URL('../lib/final-state.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { parseFinal, canStartFinal, finalStorageKey } = await import('data:text/javascript;base64,' + Buffer.from(compiled).toString('base64'));
const id = 'a79b0d7f-5ee1-4577-8718-905b3f1742b4';
const state = { job_id: id, task: 'classification', status: 'not_started', score_scope: 'reserved_test', actual_final_fit_evaluations: null, actual_model_calls: 0, model_exported: false, promotion_allowed: false, test_metrics: null };
test('starting requires loaded not-started state, explicit confirmation, and no previous attempt or request in flight', () => {
  assert.equal(canStartFinal(null, true, false, false), false);
  assert.equal(canStartFinal(state, false, false, false), false);
  assert.equal(canStartFinal(state, true, true, false), false);
  assert.equal(canStartFinal(state, true, false, true), false);
  assert.equal(canStartFinal(state, true, false, false), true);
  for (const status of ['reserved', 'completed', 'failed', 'timed_out', 'blocked']) {
    assert.equal(canStartFinal({ ...state, status }, true, false, false), false);
  }
  assert.notEqual(finalStorageKey(id), finalStorageKey('another-job'));
});
test('final responses must match the exact search, task, scope and accounting', () => {
  assert.deepEqual(parseFinal(state, id, 'classification'), state);
  for (const changes of [{ job_id: 'other' }, { task: 'regression' }, { score_scope: 'validation' }, { status: 'unknown' }, { actual_model_calls: 1 }, { model_exported: true }, { promotion_allowed: true }, { test_metrics: { accuracy: 1 } }]) {
    assert.throws(() => parseFinal({ ...state, ...changes }, id, 'classification'));
  }
});
test('completed classification and regression metrics are finite and bounded appropriately', () => {
  const completed = { ...state, status: 'completed', actual_final_fit_evaluations: 1, test_metrics: { accuracy: .9375, f1_macro: .93747 } };
  assert.equal(parseFinal(completed, id, 'classification').test_metrics.accuracy, .9375);
  for (const metrics of [{ accuracy: NaN, f1_macro: 1 }, { accuracy: 1.1, f1_macro: 1 }, { accuracy: 1 }, { accuracy: 1, f1_macro: true }]) {
    assert.throws(() => parseFinal({ ...completed, test_metrics: metrics }, id, 'classification'));
  }
  const regression = { ...completed, task: 'regression', test_metrics: { rmse: 2, mae: 1, r2: -2 } };
  assert.equal(parseFinal(regression, id, 'regression').test_metrics.r2, -2);
  assert.throws(() => parseFinal({ ...regression, test_metrics: { rmse: -1, mae: 1, r2: 1 } }, id, 'regression'));
  assert.throws(() => parseFinal({ ...completed, actual_final_fit_evaluations: 2 }, id, 'classification'));
});
