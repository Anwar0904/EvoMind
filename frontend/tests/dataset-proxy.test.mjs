import { test, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import ts from 'typescript';

// Execute the production helper after TypeScript erasure; no test-only copy.
const source = readFileSync(new URL('../lib/dataset-proxy.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { proxyDataset } = await import('data:text/javascript;base64,' + Buffer.from(compiled).toString('base64'));
const originalFetch = globalThis.fetch;
const originalBase = process.env.API_BASE_URL;
afterEach(() => {
  globalThis.fetch = originalFetch;
  if (originalBase === undefined) delete process.env.API_BASE_URL; else process.env.API_BASE_URL = originalBase;
});
const id = 'a79b0d7f-5ee1-4577-8718-905b3f1742b4';
const req = (body = 'x,y\n1,a', headers = {}) => new Request('http://localhost:3000/api/datasets', {
  method: 'POST', body, headers: { 'content-type': 'text/csv', ...headers },
});

test('upload preserves CSV bytes and uses only configured API destination', async () => {
  process.env.API_BASE_URL = 'http://127.0.0.1:8000/';
  globalThis.fetch = async (url, options) => {
    assert.equal(url, 'http://127.0.0.1:8000/api/v1/datasets');
    assert.equal(new TextDecoder().decode(options.body), 'x,y\n1,a');
    assert.equal(options.headers['Content-Type'], 'text/csv');
    assert.equal(options.redirect, 'error');
    return Response.json({ dataset_id: id }, { status: 201 });
  };
  const result = await proxyDataset(req(), 'upload');
  assert.equal(result.status, 201);
  assert.equal((await result.json()).dataset_id, id);
});

test('invalid IDs and cross-origin requests start no upstream work', async () => {
  globalThis.fetch = () => assert.fail('Unexpected upstream call');
  assert.equal((await proxyDataset(req(), 'setup', '../private')).status, 400);
  assert.equal((await proxyDataset(req('', { origin: 'https://unrelated.example' }), 'upload')).status, 403);
});

test('wrong types, compressed requests and invalid declared lengths are rejected', async () => {
  globalThis.fetch = () => assert.fail('Unexpected upstream call');
  for (const [headers, status] of [[{ 'content-type': 'application/json' }, 415], [{ 'content-encoding': 'gzip' }, 415], [{ 'content-length': '-1' }, 400], [{ 'content-length': '10485761' }, 413]]) {
    assert.equal((await proxyDataset(req('x,y', headers), 'upload')).status, status);
  }
});

test('streamed upload cannot bypass size cap without Content-Length', async () => {
  globalThis.fetch = () => assert.fail('Unexpected upstream call');
  let cancelled = false;
  const stream = new ReadableStream({ pull(c) { c.enqueue(new Uint8Array(1024 * 1024)); }, cancel() { cancelled = true; } });
  const request = new Request('http://localhost:3000/api/datasets', { method: 'POST', body: stream, duplex: 'half', headers: { 'content-type': 'text/csv' } });
  assert.equal((await proxyDataset(request, 'upload')).status, 413);
  assert.equal(cancelled, true);
});

test('setup body and selected ID are forwarded', async () => {
  const payload = JSON.stringify({ target: 'class', task: 'classification', metric: 'accuracy' });
  globalThis.fetch = async (url, options) => {
    assert.ok(url.endsWith(`/api/v1/datasets/${id}/setup`));
    assert.equal(new TextDecoder().decode(options.body), payload);
    return Response.json({ metric: 'accuracy', training_started: false });
  };
  const response = await proxyDataset(req(payload, { 'content-type': 'application/json' }), 'setup', id);
  assert.equal((await response.json()).training_started, false);
});

test('backend validation errors do not echo submitted inputs', async () => {
  globalThis.fetch = async () => Response.json({ detail: [{ input: 'private value' }] }, { status: 422 });
  const response = await proxyDataset(req(), 'upload');
  assert.equal(response.status, 422);
  assert.ok(!(await response.text()).includes('private value'));
});

test('unavailable API and internal errors produce safe messages', async () => {
  globalThis.fetch = async () => { throw new Error('/secret/server/path'); };
  assert.equal((await proxyDataset(req(), 'upload')).status, 502);
  globalThis.fetch = async () => new Response('/private/traceback', { status: 500 });
  const response = await proxyDataset(req(), 'upload');
  assert.equal(response.status, 502);
  assert.ok(!(await response.text()).includes('/private'));
});

test('delete has no body and preserves 204 response', async () => {
  globalThis.fetch = async (url, options) => {
    assert.ok(url.endsWith(id)); assert.equal(options.method, 'DELETE'); assert.equal(options.body, undefined);
    return new Response(null, { status: 204 });
  };
  assert.equal((await proxyDataset(new Request('http://localhost:3000/api/datasets/' + id, { method: 'DELETE' }), 'delete', id)).status, 204);
});
