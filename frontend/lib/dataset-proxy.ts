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

export async function proxyDataset(request: Request, operation: 'upload' | 'setup' | 'delete' | 'search' | 'status' | 'results' | 'final-status' | 'final-start', id?: string): Promise<Response> {
  const origin = request.headers.get('origin');
  const expectedOrigin = new URL(process.env.APP_ORIGIN ?? request.url).origin;
  if (origin && origin !== expectedOrigin) return error(403, 'Cross-origin requests are not allowed.');
  if (operation !== 'upload' && (!id || !uuid.test(id))) return error(400, 'Invalid dataset ID.');
  const finalOperation = operation === 'final-status' || operation === 'final-start';
  const readOnly = operation === 'status' || operation === 'results' || operation === 'final-status';
  const contentType = operation === 'upload' ? 'text/csv' : 'application/json';
  const limit = operation === 'upload' ? CSV_LIMIT : JSON_LIMIT;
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
  if (operation === 'final-start') {
    try {
      const value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(body));
      if (!value || value.confirmed !== true || Object.keys(value).length !== 1) return error(422, 'Explicit final-evaluation confirmation is required.');
    } catch { return error(422, 'Invalid final-evaluation confirmation.'); }
  }
  const suffix = operation === 'upload' ? '' : `/${id}${operation === 'setup' ? '/setup' : operation === 'search' ? '/searches' : ''}`;
  const path = finalOperation ? `/searches/${id}/final-evaluation` : operation === 'results' ? `/searches/${id}/results` : operation === 'status' ? `/searches/${id}` : `/datasets${suffix}`;
  try {
    const upstream = await fetch(`${apiBase()}/api/v1${path}`, {
      method: readOnly ? 'GET' : operation === 'delete' ? 'DELETE' : 'POST',
      headers: operation === 'delete' || readOnly ? {} : { 'Content-Type': contentType },
      body, cache: 'no-store', redirect: 'error', signal: AbortSignal.timeout(operation === 'final-start' ? 120000 : 30000),
    });
    if (upstream.status === 204) return new Response(null, { status: 204 });
    if (upstream.status >= 500 && finalOperation) return error(upstream.status, 'Final evaluation could not be confirmed. Check saved final status; preserve receipts and do not start another attempt.');
    if (upstream.status >= 500) return error(502, 'The API could not complete the request. Check the API terminal.');
    const result = await upstream.json();
    // Do not forward backend validation inputs (which may contain submitted values).
    if (!upstream.ok) return error(upstream.status, typeof result.detail === 'string' ? result.detail : 'Invalid setup. Check the target, task, metric and feature choices.');
    return Response.json(result, { status: upstream.status, headers: { 'Cache-Control': 'no-store' } });
  } catch {
    return error(502, finalOperation ? 'Final evaluation is unavailable or the response was lost. Check saved final status; do not submit again.' : operation === 'search' ? 'Submission could not be confirmed. Check status or retry this same request.' : operation === 'results' ? 'Results are unavailable. Retry loading results; no training will start.' : operation === 'status' ? 'Status is unavailable. This does not mean the search stopped.' : 'Cannot reach the API, or the request timed out. Check that it is running. An upload may have completed; avoid repeated retries.');
  }
}
