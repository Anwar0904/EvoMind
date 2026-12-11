'use client';
import ModelExport from './model-export';
import { useEffect, useRef, useState } from 'react';
import { canStartFinal, finalStorageKey, parseFinal, type FinalState } from '../lib/final-state';

const labels: Record<string, string> = { accuracy: 'Accuracy', f1_macro: 'Macro-F1', rmse: 'RMSE', mae: 'MAE', r2: 'R²' };
export default function FinalEvaluation({ jobId, task, onBusyChange }: {
  jobId: string; task: string; onBusyChange: (busy: boolean) => void;
}) {
  const [exportBusy, setExportBusy] = useState(false);
  function exportBusyChanged(value: boolean) { setExportBusy(value); onBusyChange(value); }
  const [state, setState] = useState<FinalState | null>(null);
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
        const attemptedBefore = localStorage.getItem(finalStorageKey(jobId)) !== null;
        const response = await fetch(`/api/searches/${jobId}/final-evaluation`, { cache: 'no-store', signal: controller.signal });
        if (!response.ok) throw new Error('Cannot load saved final status. Check the API, then check status again.');
        const next = parseFinal(await response.json(), jobId, task);
        if (!active) return;
        setAttempted(attemptedBefore); setState(next); setError(''); setConfirmed(false);
      } catch (e) {
        if (!active) return;
        setState(null); setError(e instanceof Error ? e.message : 'Final status is unavailable.');
      }
    }
    void load();
    return () => { active = false; controller.abort(); };
  }, [jobId, task, version]);

  async function start() {
    if (inFlight.current || !canStartFinal(state, confirmed, attempted, busy)) return;
    inFlight.current = true; setBusy(true); onBusyChange(true); setError('');
    try {
      // Persist before POST. A lost response or refresh must never auto-resubmit.
      if (localStorage.getItem(finalStorageKey(jobId)) !== null) {
        setAttempted(true);
        throw new Error('An attempt was already recorded in this browser. Check saved final status.');
      }
      localStorage.setItem(finalStorageKey(jobId), 'attempted');
      setAttempted(true); setConfirmed(false);
      const response = await fetch(`/api/searches/${jobId}/final-evaluation`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ confirmed: true }), signal: AbortSignal.timeout(135000),
      });
      if (!response.ok) throw new Error('Evaluation could not be confirmed. Use Check saved final status; do not submit another attempt.');
      const next = parseFinal(await response.json(), jobId, task);
      if (alive.current) setState(next);
    } catch (e) {
      if (alive.current) setError(e instanceof Error ? e.message : 'Response lost. Check saved final status.');
    } finally {
      inFlight.current = false;
      if (alive.current) { setBusy(false); onBusyChange(false); }
    }
  }
  return <section className="final-evaluation" aria-labelledby={`final-title-${jobId}`}>
    <h3 id={`final-title-${jobId}`}>Final evaluation · Reserved test</h3>
    <p className="help">Evaluate the frozen winning model on data held out of search. These scores must not be used to tune or select models. No model is exported.</p>
    <div role="status" aria-live="polite">
      {busy ? <p>Final evaluation requested. Allow up to two minutes. Closing this page does not cancel server work.</p> :
        <p>{state ? `Final status: ${state.status.replaceAll('_', ' ')}` : 'Saved final status has not been loaded.'}</p>}
      {state?.status === 'completed' && <>
        <dl className="summary-list">{Object.entries(state.test_metrics!).map(([key, value]) =>
          <div key={key}><dt>Reserved-test {labels[key]}</dt><dd>{value.toFixed(6)}</dd></div>)}</dl>
        <p>Final fits: 1 · LLM calls: 0 · Model exported by final evaluation: No</p>
        <p className="help">Saved result loaded from the server. This is separate from the validation scores above.</p>
      </>}
      {state && ['reserved', 'failed', 'timed_out', 'blocked'].includes(state.status) &&
        <p>An attempt is active, interrupted, ended, or already claimed. No new fit will be started here. Preserve all receipts and check saved status.</p>}
    </div>
    {state?.status === 'not_started' && !attempted && <>
      <label className="check"><input type="checkbox" checked={confirmed} disabled={busy} onChange={e => setConfirmed(e.target.checked)} />I confirm this frozen winner and want to use the reserved test for final evaluation.</label>
      <button type="button" className="primary" disabled={!canStartFinal(state, confirmed, attempted, busy)} onClick={start}>Evaluate reserved test</button>
    </>}
    {state?.status === 'not_started' && attempted && <p className="help">This browser recorded an attempt, but the server has not confirmed it. Check status and the API terminal. This page will not submit again.</p>}
    <div className="search-actions"><button type="button" disabled={busy || exportBusy} onClick={() => { setState(null); setConfirmed(false); setVersion(v => v + 1); }}>Check saved final status</button></div>
    {state?.status === 'completed' && <ModelExport key={jobId} jobId={jobId} task={task} onBusyChange={exportBusyChanged} />}
    {error && <p className="error" role="alert">{error}</p>}
  </section>;
}
