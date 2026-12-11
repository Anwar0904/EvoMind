import { createHash } from 'node:crypto';
// Server-side only: the browser cannot choose an upstream URL or filesystem path.
const CSV_LIMIT = 10 * 1024 * 1024;
const JSON_LIMIT = 1024 * 1024;
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function apiBase(): string {
  return (process.env.API_BASE_URL ?? 'http://127.0.0.1:8000').replace(/\/$/, '');
}

function error(status: number, detail: string) {
  return Response.json({ detail }, { status, headers: { 'Cache-Control': 'no-store' } });
}

export async function proxyDataset(request: Request, operation: 'upload' | 'setup' | 'delete' | 'search' | 'status' | 'results' | 'final-status' | 'final-start' | 'export-status' | 'export-start' | 'export-download' | 'prediction-schema' | 'predict', id?: string): Promise<Response> {
  const origin = request.headers.get('origin');
  const expectedOrigin = new URL(process.env.APP_ORIGIN ?? request.url).origin;
  if (origin && origin !== expectedOrigin) return error(403, 'Cross-origin requests are not allowed.');
  if (operation !== 'upload' && (!id || !uuid.test(id))) return error(400, 'Invalid dataset ID.');
  const predictionOperation = operation === 'prediction-schema' || operation === 'predict';
  if (operation === 'predict' && request.headers.get('x-evomind-predict-confirmed') !== 'true') return error(422, 'Explicit prediction confirmation is required.');
  const exportOperation = operation.startsWith('export-');
  const finalOperation = operation === 'final-status' || operation === 'final-start';
  const readOnly = operation === 'status' || operation === 'results' || operation === 'final-status' || operation === 'export-status' || operation === 'export-download' || operation === 'prediction-schema';
  const contentType = (operation === 'upload' || operation === 'predict') ? 'text/csv' : 'application/json';
  const limit = (operation === 'upload' || operation === 'predict') ? CSV_LIMIT : JSON_LIMIT;
  let body: Uint8Array<ArrayBuffer> | undefined;
  if (operation !== 'delete' && !readOnly) {
    if (request.headers.get('content-type')?.split(';')[0].trim().toLowerCase() !== contentType) return error(415, `Use ${contentType}.`);
    if ((request.headers.get('content-encoding') ?? 'identity') !== 'identity') return error(415, 'Compressed requests are not supported.');
    const length = request.headers.get('content-length');
    if (length !== null && (!/^\d+$/.test(length) || !Number.isSafeInteger(Number(length)))) return error(400, 'Invalid Content-Length.');
    if (length !== null && Number(length) > limit) return error(413, 'Request exceeds the size limit.');
    const reader = request.body?.getReader();
    if (!reader) return error(400, 'Request body is empty.');
    const chunks: Uint8Array[] = [];
    let size = 0;
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        size += value.byteLength;
        if (size > limit) {
          await reader.cancel();
          return error(413, 'Request exceeds the size limit.');
        }
        chunks.push(value);
      }
    } catch {
      return error(400, 'Could not read the request.');
    } finally { reader.releaseLock(); }
    body = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) { body.set(chunk, offset); offset += chunk.byteLength; }
  }
  if (operation === 'final-start' || operation === 'export-start') {
    try {
      const value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(body));
      if (!value || value.confirmed !== true || Object.keys(value).length !== 1) return error(422, 'Explicit confirmation is required.');
    } catch { return error(422, 'Invalid confirmation.'); }
  }
  const suffix = operation === 'upload' ? '' : `/${id}${operation === 'setup' ? '/setup' : operation === 'search' ? '/searches' : ''}`;
  const path = predictionOperation ? `/searches/${id}/${operation === 'predict' ? 'predictions' : 'prediction-schema'}` : exportOperation ? `/searches/${id}/model-export${operation === 'export-download' ? '/download' : ''}` : finalOperation ? `/searches/${id}/final-evaluation` : operation === 'results' ? `/searches/${id}/results` : operation === 'status' ? `/searches/${id}` : `/datasets${suffix}`;
  try {
    const upstream = await fetch(`${apiBase()}/api/v1${path}`, {
      method: readOnly ? 'GET' : operation === 'delete' ? 'DELETE' : 'POST',
      headers: operation === 'delete' || readOnly ? {} : { 'Content-Type': contentType, ...(operation === 'predict' ? { 'X-EvoMind-Predict-Confirmed': 'true' } : {}) },
      body, cache: 'no-store', redirect: 'error', signal: AbortSignal.timeout((operation === 'final-start' || exportOperation || predictionOperation) ? 120000 : 30000),
    });
    if (predictionOperation && !upstream.ok) {
      await upstream.body?.cancel();
      return error(upstream.status, upstream.status === 422 ? 'Invalid prediction CSV. Check the exact feature columns, numeric values and row limit.' : upstream.status === 409 ? 'Prediction is busy or the saved export is not ready.' : 'Prediction is unavailable. Check the API and saved export.');
    }
    if (exportOperation && !upstream.ok) {
      await upstream.body?.cancel();
      return error(upstream.status, 'Export is unavailable. Check saved export status and preserve receipts.');
    }
    if (operation === 'export-download') return await downloadResponse(upstream, id!);
    if (upstream.status === 204) return new Response(null, { status: 204 });
    if (upstream.status >= 500 && finalOperation) return error(upstream.status, 'Final evaluation could not be confirmed. Check saved final status; preserve receipts and do not start another attempt.');
    if (upstream.status >= 500) return error(502, 'The API could not complete the request. Check the API terminal.');
    const result = predictionOperation ? await boundedPredictionJSON(upstream) : await upstream.json();
    // Do not forward backend validation inputs (which may contain submitted values).
    if (!upstream.ok) return error(upstream.status, typeof (result as {detail?: unknown}).detail === 'string' ? (result as {detail: string}).detail : 'Invalid setup. Check the target, task, metric and feature choices.');
    return Response.json(result, { status: upstream.status, headers: { 'Cache-Control': 'no-store' } });
  } catch {
    return error(502, predictionOperation ? 'Prediction response was lost or unavailable. No automatic retry was sent; no training is performed.' : exportOperation ? 'Export response was lost or unavailable. Check saved export status; do not submit again.' : finalOperation ? 'Final evaluation is unavailable or the response was lost. Check saved final status; do not submit again.' : operation === 'search' ? 'Submission could not be confirmed. Check status or retry this same request.' : operation === 'results' ? 'Results are unavailable. Retry loading results; no training will start.' : operation === 'status' ? 'Status is unavailable. This does not mean the search stopped.' : 'Cannot reach the API, or the request timed out. Check that it is running. An upload may have completed; avoid repeated retries.');
  }
}

async function downloadResponse(upstream: Response, id: string): Promise<Response> {
  const max = 257 * 1024 * 1024;
  const hash = upstream.headers.get('x-artifact-sha256');
  const length = upstream.headers.get('content-length');
  if (upstream.status !== 200 || upstream.headers.get('content-type')?.split(';')[0] !== 'application/zip' ||
      !hash || !/^[a-f0-9]{64}$/.test(hash) ||
      (length !== null && (!/^\d+$/.test(length) || !Number.isSafeInteger(Number(length)) || Number(length) > max))) {
    await upstream.body?.cancel();
    return error(502, 'Invalid model download response. Check saved export status.');
  }
  const reader = upstream.body?.getReader();
  if (!reader) return error(502, 'Model download is empty.');
  const chunks: Uint8Array[] = [];
  const digest = createHash('sha256');
  let size = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > max) { await reader.cancel(); return error(502, 'Model download exceeds the size limit.'); }
      digest.update(value); chunks.push(value);
    }
  } finally { reader.releaseLock(); }
  if (!size || (length !== null && size !== Number(length)) || digest.digest('hex') !== hash)
    return error(502, 'Model download integrity check failed.');
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return new Response(bytes, { headers: {
    'Content-Type': 'application/zip', 'Content-Length': String(size),
    'Content-Disposition': `attachment; filename="evomind-${id}.zip"`,
    'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff', 'X-Artifact-SHA256': hash,
  } });
}

async function boundedPredictionJSON(response: Response): Promise<unknown> {
  const reader = response.body?.getReader();
  if (!reader) throw new Error('Missing prediction response');
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > 32 * 1024 * 1024) { await reader.cancel(); throw new Error('Prediction response too large'); }
      chunks.push(value);
    }
  } finally { reader.releaseLock(); }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(bytes));
}
