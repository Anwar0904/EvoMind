import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import ts from 'typescript';
const source = readFileSync(new URL('../lib/search-state.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { makeSubmission, parseSubmission, parseJob, terminal } = await import('data:text/javascript;base64,' + Buffer.from(compiled).toString('base64'));
const id = 'a79b0d7f-5ee1-4577-8718-905b3f1742b4';
const dataset = { dataset_id: id, sha256: 'a'.repeat(64) };
const setup = { target: 'class', task: 'classification', metric: 'accuracy', numeric_columns: ['x'] };
const submission = () => makeSubmission(dataset, setup, 'mutation_only', 12, id);
test('saved submission preserves exact retry identity, confirmation and feature selection', () => {
  const initial = submission();
  assert.deepEqual(parseSubmission(JSON.stringify(initial)), initial);
  assert.equal(initial.settings.confirmed, true);
  assert.equal(initial.settings.request_id, id);
  assert.equal(initial.settings.source_sha256, dataset.sha256);
  assert.notEqual(initial.settings.numeric_columns, setup.numeric_columns);
});
test('missing review, invalid budget and LLM strategy cannot create requests', () => {
  for (const fits of [NaN, 1, 33, 2.5]) assert.throws(() => makeSubmission(dataset, setup, 'random', fits, id));
  assert.throws(() => makeSubmission(dataset, { ...setup, task: null }, 'random', 12, id));
  assert.throws(() => makeSubmission(dataset, setup, 'llm_guided', 12, id));
});
test('corrupt saved request and incompatible metric are rejected', () => {
  assert.throws(() => parseSubmission('{'));
  for (const changes of [{ metric: 'rmse' }, { confirmed: false }, { request_id: '../secret' }, { numeric_columns: [1] }, { source_sha256: 'changed' }]) {
    const value = submission(); Object.assign(value.settings, changes);
    assert.throws(() => parseSubmission(JSON.stringify(value)));
  }
  assert.equal(makeSubmission(dataset, { ...setup, task: 'regression', metric: 'mae' }, 'random', 2, id).settings.metric, 'mae');
});
test('status must match saved job and reports bounded fit counts', () => {
  const state = { job_id: id, dataset_id: id, status: 'running', detail: 'Running', actual_fit_evaluations: null, actual_model_calls: 0, reserved_test_evaluation: 'not_performed' };
  assert.equal(parseJob(state, submission()), state);
  for (const changes of [{ job_id: 'other' }, { status: 'unknown' }, { actual_fit_evaluations: 13 }, { actual_model_calls: 1 }]) assert.throws(() => parseJob({ ...state, ...changes }, submission()));
  assert.equal(terminal('running'), false);
  for (const status of ['completed', 'failed', 'timed_out', 'interrupted']) assert.equal(terminal(status), true);
});
