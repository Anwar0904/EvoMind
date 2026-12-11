'use client';
import PredictionPanel from './prediction-panel';
import { useEffect, useRef, useState } from 'react';
import { canStartExport, exportStorageKey, parseExport, type ExportState } from '../lib/export-state';

export default function ModelExport({ jobId, task, onBusyChange }: {
  jobId: string; task: string; onBusyChange: (busy: boolean) => void;
}) {
  const [predictionBusy, setPredictionBusy] = useState(false);
  function predictionBusyChanged(value: boolean) {setPredictionBusy(value); onBusyChange(value);}
  const [state, setState] = useState<ExportState | null>(null);
  const [confirmed, setConfirmed] = useState(false);
  const [attempted, setAttempted] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [version, setVersion] = useState(0);
  const inFlight = useRef(false);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; };
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    async function load() {
      try {
        const attemptedBefore = localStorage.getItem(exportStorageKey(jobId)) !== null;
        const response = await fetch(`/api/searches/${jobId}/model-export`, { cache: 'no-store', signal: controller.signal });
        if (!response.ok) throw new Error('Cannot load saved export status. Check the API, then check status again.');
        const next = parseExport(await response.json(), jobId, task);
        if (!active) return;
        setAttempted(attemptedBefore); setState(next); setError(''); setConfirmed(false);
      } catch (e) {
        if (!active) return;
        setState(null); setError(e instanceof Error ? e.message : 'Export status is unavailable.');
      }
    }
    void load();
    return () => { active = false; controller.abort(); };
  }, [jobId, task, version]);

  async function start() {
    if (inFlight.current || !canStartExport(state, confirmed, attempted, busy)) return;
    inFlight.current = true; setBusy(true); onBusyChange(true); setError('');
    try {
      // Persist before POST. A lost response or refresh must never auto-resubmit.
      if (localStorage.getItem(exportStorageKey(jobId)) !== null) {
        setAttempted(true);
        throw new Error('An attempt was already recorded in this browser. Check saved export status.');
      }
      localStorage.setItem(exportStorageKey(jobId), 'attempted');
      setAttempted(true); setConfirmed(false);
      const response = await fetch(`/api/searches/${jobId}/model-export`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ confirmed: true }), signal: AbortSignal.timeout(135000),
      });
      if (!response.ok) throw new Error('Export could not be confirmed. Use Check saved export status; do not submit another attempt.');
      const next = parseExport(await response.json(), jobId, task);
      if (alive.current) setState(next);
    } catch (e) {
      if (alive.current) setError(e instanceof Error ? e.message : 'Response lost. Check saved export status.');
    } finally {
      inFlight.current = false;
      if (alive.current) { setBusy(false); onBusyChange(false); }
    }
  }
  return <section className="final-evaluation" aria-labelledby={`export-title-${jobId}`}>
    <h3 id={`export-title-${jobId}`}>Export your model</h3>
    <p className="help">Create a downloadable model with one additional fit on training and validation rows. The reserved test is not scored again. The final-test scores above do not measure this new fitted model.</p>
    <div role="status" aria-live="polite">
      <p>{busy ? 'Export requested. Allow up to two minutes. Closing this page does not cancel server work.' : state ? `Export status: ${state.status.replaceAll('_', ' ')}` : 'Saved export status has not been loaded.'}</p>
      {state?.status === 'completed' && <>
        <p>Model ready · Additional fits: 1 · LLM calls: 0 · Test rescored: No</p>
        <p className="wrap">Model ID: {state.model_id}</p>
        <p>Bundle size: {state.size_bytes!.toLocaleString()} bytes</p>
        <p className="wrap">SHA-256: <code>{state.bundle_sha256}</code></p>
        <a className="primary" href={`/api/searches/${jobId}/model-export/download`} download>Download model ZIP</a>
        <p className="help">Only load trusted model bundles in a compatible Python environment. This download does not deploy the model.</p>
      </>}
      {state && ['reserved', 'failed', 'timed_out'].includes(state.status) &&
        <p>This attempt is active, interrupted, or ended. Check saved export status. Preserve the model and receipts; no new fit will be submitted here.</p>}
    </div>
    {state?.status === 'not_started' && !attempted && <>
      <label className="check"><input type="checkbox" checked={confirmed} disabled={busy} onChange={e => setConfirmed(e.target.checked)} />I want one additional development-data fit to create a downloadable model.</label>
      <button type="button" className="primary" disabled={!canStartExport(state, confirmed, attempted, busy)} onClick={start}>Export model</button>
    </>}
    {state?.status === 'not_started' && attempted && <p className="help">This browser recorded an export request but the server has not confirmed it. Check saved status and the API terminal; this page will not submit again.</p>}
    <div className="search-actions"><button type="button" disabled={busy || predictionBusy} onClick={() => { setState(null); setConfirmed(false); setVersion(v => v + 1); }}>Check saved export status</button></div>
    {state?.status === 'completed' && <PredictionPanel key={state.model_id} jobId={jobId} modelId={state.model_id!} task={task} bundleHash={state.bundle_sha256!} onBusyChange={predictionBusyChanged} />}
    {error && <p className="error" role="alert">{error}</p>}
  </section>;
}
