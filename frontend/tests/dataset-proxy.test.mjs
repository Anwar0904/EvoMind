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

test('search forwards exact request without cookies; status GET has no body or caching', async () => {
  const body = JSON.stringify({ request_id: id, confirmed: true });
  globalThis.fetch = async (url, options) => {
    assert.equal(url, `http://127.0.0.1:8000/api/v1/datasets/${id}/searches`);
    assert.equal(options.method, 'POST');
    assert.equal(new TextDecoder().decode(options.body), body);
    assert.equal(options.headers.cookie, undefined);
    return Response.json({ job_id: id, status: 'queued' }, { status: 202 });
  };
  process.env.API_BASE_URL = 'http://127.0.0.1:8000';
  const result = await proxyDataset(req(body, { 'content-type': 'application/json', cookie: 'private' }), 'search', id);
  assert.equal(result.status, 202);
  assert.equal(result.headers.get('cache-control'), 'no-store');
  globalThis.fetch = async (url, options) => {
    assert.equal(url, `http://127.0.0.1:8000/api/v1/searches/${id}`);
    assert.equal(options.method, 'GET'); assert.equal(options.body, undefined);
    assert.equal(options.cache, 'no-store'); assert.equal(options.redirect, 'error');
    return Response.json({ status: 'completed' });
  };
  assert.equal((await proxyDataset(new Request('http://localhost:3000/api/searches/' + id), 'status', id)).status, 200);
});
test('configured browser origin works despite internal hostname; other origins stay blocked', async () => {
  const previous = process.env.APP_ORIGIN;
  try {
    process.env.APP_ORIGIN = 'http://127.0.0.1:3000';
    globalThis.fetch = async () => Response.json({ status: 'queued' }, { status: 202 });
    assert.equal((await proxyDataset(req('{}', { origin: 'http://127.0.0.1:3000', 'content-type': 'application/json' }), 'search', id)).status, 202);
    globalThis.fetch = () => assert.fail('Cross-origin request forwarded');
    assert.equal((await proxyDataset(req('{}', { origin: 'https://evil.example' }), 'search', id)).status, 403);
    assert.equal((await proxyDataset(req(), 'status', '../private')).status, 400);
  } finally { if (previous === undefined) delete process.env.APP_ORIGIN; else process.env.APP_ORIGIN = previous; }
});
test('search errors retain HTTP status and lost-response guidance preserves retry identity', async () => {
  for (const code of [404, 409, 422]) {
    globalThis.fetch = async () => Response.json({ detail: [{ input: 'secret' }] }, { status: code });
    const result = await proxyDataset(req('{}', { 'content-type': 'application/json' }), 'search', id);
    assert.equal(result.status, code); assert.ok(!(await result.text()).includes('secret'));
  }
  globalThis.fetch = async () => { throw Error('private'); };
  const result = await proxyDataset(req('{}', { 'content-type': 'application/json' }), 'search', id);
  assert.match((await result.json()).detail, /same request/);
});

test('results GET uses fixed destination without body or credentials', async () => {
  globalThis.fetch = async (url, options) => {
    assert.equal(url, 'http://127.0.0.1:8000/api/v1/searches/' + id + '/results');
    assert.equal(options.method, 'GET');
    assert.equal(options.body, undefined);
    assert.deepEqual(options.headers, {});
    assert.equal(options.cache, 'no-store');
    return Response.json({ score_scope: 'validation', candidates: [] });
  };
  delete process.env.API_BASE_URL;
  const response = await proxyDataset(new Request('http://localhost:3000/api/searches/' + id + '/results', { headers: { cookie: 'private=value' } }), 'results', id);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('cache-control'), 'no-store');
});

test('results unavailable response preserves status and never submits', async () => {
  globalThis.fetch = async (_url, options) => {
    assert.equal(options.method, 'GET');
    return Response.json({ detail: 'Results require a completed search.' }, { status: 409 });
  };
  const response = await proxyDataset(new Request('http://localhost:3000/api/searches/' + id + '/results'), 'results', id);
  assert.equal(response.status, 409);
});

test('final evaluation GET is read only; POST requires exact confirmation and gets a longer deadline', async () => {
  const timeouts = [];
  const originalTimeout = AbortSignal.timeout;
  AbortSignal.timeout = ms => { timeouts.push(ms); return new AbortController().signal; };
  try {
    let calls = 0;
    globalThis.fetch = async (url, options) => {
      calls++;
      assert.equal(new URL(url).pathname, `/api/v1/searches/${id}/final-evaluation`);
      assert.equal(options.cache, 'no-store');
      assert.equal(options.redirect, 'error');
      assert.equal(options.headers.cookie, undefined);
      if (options.method === 'GET') assert.equal(options.body, undefined);
      else assert.deepEqual(JSON.parse(new TextDecoder().decode(options.body)), { confirmed: true });
      return Response.json({ status: 'completed' });
    };
    const request = body => req(body, { 'content-type': 'application/json', cookie: 'secret' });
    for (const body of ['{}', '{"confirmed":false}', '{"confirmed":1}', '{"confirmed":true,"path":"/private"}', 'null', 'broken']) {
      assert.equal((await proxyDataset(request(body), 'final-start', id)).status, 422);
    }
    assert.equal(calls, 0);
    assert.equal((await proxyDataset(new Request('http://localhost:3000/api/searches'), 'final-status', id)).status, 200);
    assert.equal((await proxyDataset(request('{"confirmed":true}'), 'final-start', id)).status, 200);
    assert.deepEqual(timeouts, [30000, 120000]);
    assert.equal(calls, 2);
    assert.equal((await proxyDataset(request('{"confirmed":true}'), 'final-start', '../bad')).status, 400);
    assert.equal((await proxyDataset(req('{"confirmed":true}', { 'content-type': 'application/json', origin: 'https://evil.example' }), 'final-start', id)).status, 403);
    assert.equal(calls, 2);
  } finally { AbortSignal.timeout = originalTimeout; }
});

test('final errors preserve HTTP status and lost responses direct users to GET without retrying POST', async () => {
  let calls = 0;
  globalThis.fetch = async () => { calls++; throw new Error('secret backend path'); };
  const response = await proxyDataset(req('{"confirmed":true}', { 'content-type': 'application/json' }), 'final-start', id);
  assert.equal(calls, 1);
  assert.equal(response.status, 502);
  assert.match((await response.json()).detail, /Check saved final status/);
  globalThis.fetch = async () => Response.json({ detail: 'private internals' }, { status: 503 });
  const failed = await proxyDataset(new Request('http://localhost:3000'), 'final-status', id);
  assert.equal(failed.status, 503);
  assert.equal(failed.headers.get('cache-control'), 'no-store');
  assert.doesNotMatch(await failed.text(), /private internals/);
});
