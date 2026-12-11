import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import ts from 'typescript';
const source = readFileSync(new URL('../lib/export-state.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { parseExport, canStartExport, exportStorageKey } = await import('data:text/javascript;base64,' + Buffer.from(compiled).toString('base64'));
const id = 'a79b0d7f-5ee1-4577-8718-905b3f1742b4';
const state = { job_id: id, task: 'classification', status: 'not_started', actual_export_fit_evaluations: null, actual_model_calls: 0, training_scope: 'development_only', test_rescored: false, refit_model_test_metrics: null, promotion_allowed: false, model_exported: false, model_id: null, size_bytes: null, bundle_sha256: null, download_url: null };
test('export requires explicit confirmation and prevents repeated or ambiguous attempts', () => {
  assert.equal(canStartExport(state, true, false, false), true);
  for (const args of [[null,true,false,false],[state,false,false,false],[state,true,true,false],[state,true,false,true]]) assert.equal(canStartExport(...args), false);
  for (const status of ['reserved','completed','failed','timed_out']) assert.equal(canStartExport({...state,status},true,false,false),false);
  assert.notEqual(exportStorageKey(id), exportStorageKey('other'));
  assert.ok(!exportStorageKey(id).includes('final-attempt'));
});
test('unfinished exports cannot claim artifacts or known fit counts', () => {
  assert.deepEqual(parseExport(state,id,'classification'),state);
  for (const changes of [{job_id:'other'},{task:'regression'},{actual_model_calls:1},{training_scope:'test'},{test_rescored:true},{refit_model_test_metrics:{}},{promotion_allowed:true},{model_exported:true},{size_bytes:42},{actual_export_fit_evaluations:0}]) assert.throws(()=>parseExport({...state,...changes},id,'classification'));
});
test('completed classification and regression exports validate artifact and scope', () => {
  const complete = {...state,status:'completed',actual_export_fit_evaluations:1,model_exported:true,model_id:'model',size_bytes:100,bundle_sha256:'a'.repeat(64),download_url:`/api/v1/searches/${id}/model-export/download`};
  for (const task of ['classification','regression']) assert.equal(parseExport({...complete,task},id,task).model_exported,true);
  for (const changes of [{bundle_sha256:'bad'},{size_bytes:-1},{size_bytes:NaN},{size_bytes:258*1024*1024},{download_url:'https://evil.example/model'},{actual_export_fit_evaluations:2},{model_id:null},{model_exported:false}]) assert.throws(()=>parseExport({...complete,...changes},id,'classification'));
});
