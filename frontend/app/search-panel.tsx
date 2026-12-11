'use client';
import SearchResults from './search-results';
import FinalEvaluation from './final-evaluation';

import { useEffect, useRef, useState } from 'react';
import { makeSubmission, parseSubmission, parseJob, storageKey, terminal, type SearchSetup, type Submission, type Job } from '../lib/search-state';

export default function SearchPanel({ dataset, setup, onLockedChange }: {
  dataset: { dataset_id: string; sha256: string } | null;
  setup: SearchSetup | null; onLockedChange: (locked: boolean) => void;
}) {
  const [finalBusy, setFinalBusy] = useState(false);
  const [ready, setReady] = useState(false);
  const [submission, setSubmission] = useState<Submission | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [confirmed, setConfirmed] = useState(false);
  const [strategy, setStrategy] = useState('mutation_only');
  const [fits, setFits] = useState(12);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const [storageError, setStorageError] = useState(false);
  const [pollVersion, setPollVersion] = useState(0);
  const inFlight = useRef(false);
  // Bind confirmation to the exact reviewed setup and budget, not a prior review.
  const signature = JSON.stringify({ dataset, setup, strategy, fits });
  const [confirmedSignature, setConfirmedSignature] = useState('');

  useEffect(() => {
    let active = true;
    Promise.resolve().then(() => {
      if (!active) return;
      try {
        const raw = localStorage.getItem(storageKey);
        const saved = raw ? parseSubmission(raw) : null;
        setSubmission(saved); onLockedChange(!!saved);
      } catch (e) {
        setStorageError(true); onLockedChange(true);
        setError(e instanceof Error ? e.message : 'Browser storage is unavailable.');
      }
      setReady(true);
    });
    return () => { active = false; };
  }, [onLockedChange]);

  useEffect(() => {
    if (!submission) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    async function poll() {
      try {
        const response = await fetch(`/api/searches/${submission!.settings.request_id}`, { cache: 'no-store', signal: controller.signal });
        if (response.status === 404) throw new Error('No job found yet. Retry the saved request below; its ID will stay the same.');
        if (!response.ok) throw new Error('Status is unavailable. The search may still be running. Check the API and worker terminals.');
        const next = parseJob(await response.json(), submission!);
        if (stopped) return;
        setJob(next); setError('');
        if (terminal(next.status)) return;
      } catch (e) {
        if (stopped) return;
        setError(e instanceof Error ? e.message : 'Could not check status.');
      }
      if (!stopped) timer = setTimeout(poll, 3000);
    }
    void poll();
    return () => { stopped = true; controller.abort(); clearTimeout(timer); };
  }, [submission, pollVersion]);

  async function start() {
    if (inFlight.current || !ready || storageError) return;
    if (!submission && (!dataset || !setup || !confirmed || confirmedSignature !== signature)) return;
    inFlight.current = true; setSending(true); setError('');
    try {
      const saved = submission ?? makeSubmission(dataset!, setup!, strategy, fits, crypto.randomUUID());
      // Persist BEFORE any network submission. Every retry uses these exact settings.
      localStorage.setItem(storageKey, JSON.stringify(saved));
      setSubmission(saved); onLockedChange(true);
      const response = await fetch(`/api/datasets/${saved.dataset_id}/searches`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(saved.settings),
      });
      if (!response.ok) {
        const data = await response.json();
        throw new Error(typeof data.detail === 'string' ? data.detail : 'Submission was not confirmed. Retry the same request.');
      }
      setJob(parseJob(await response.json(), saved)); setPollVersion(v => v + 1);
    } catch (e) { setError(e instanceof Error ? e.message : 'Submission was not confirmed. Retry the same request.'); }
    finally { inFlight.current = false; setSending(false); }
  }

  function clear() {
    try {
      localStorage.removeItem(storageKey);
      setSubmission(null); setJob(null); setConfirmed(false); setConfirmedSignature('');
      setStorageError(false); setError(''); onLockedChange(false);
    } catch { setError('Cannot clear browser storage. Enable local storage and reload.'); }
  }

  return <section className="panel" aria-labelledby="search-title">
    <div className="section-heading"><span className="step">03</span><div><h2 id="search-title">Run your search</h2><p>Compare models using your reviewed validation metric.</p></div></div>
    {!ready ? <p>Checking for a saved search…</p> : submission ? <>
      <p><strong>{submission.settings.task} · {submission.settings.metric}</strong></p>
      <p>Target: {submission.settings.target} · Up to {submission.settings.max_evaluations} fits</p>
      <p className="dataset-id wrap">Job ID: {submission.settings.request_id}</p>
      <div role="status" aria-live="polite">
        <h3>{job?.status.replaceAll('_', ' ') ?? 'Checking submission'}</h3>
        <p>{job?.detail ?? 'Your request is saved. Checking whether the server accepted it.'}</p>
        {job?.status === 'queued' && <p>Keep the local search worker running. Queue waiting time is separate from the search limit.</p>}
        <p>Fits: {job?.actual_fit_evaluations ?? 'Available after completion'} · LLM calls: 0</p>
        <p>The development search did not evaluate the reserved test.</p>
      </div>
      {job && terminal(job.status) ? <>
        <p>{job.status === 'completed' ? 'The search report is saved on the API server. Complete final evaluation below, then export and download your model.' : 'This attempt ended. It will not automatically restart.'}</p>
        {job.status === 'completed' && <SearchResults key={submission.settings.request_id} jobId={submission.settings.request_id} />}
        {job.status === 'completed' && <FinalEvaluation key={'final-' + submission.settings.request_id} jobId={submission.settings.request_id} task={submission.settings.task} onBusyChange={setFinalBusy} />}
        <button className="primary" type="button" disabled={sending || finalBusy} onClick={clear}>Prepare another search</button>
      </> : <div className="search-actions">
        <button type="button" disabled={sending} onClick={() => setPollVersion(v => v + 1)}>Check status</button>
        <button type="button" disabled={sending} onClick={start}>{sending ? 'Submitting…' : 'Retry same request'}</button>
      </div>}
      <button type="button" className="text-button" disabled={sending || finalBusy} onClick={() => { if (window.confirm("Forget this browser record? This does NOT cancel the server job. Starting another search may duplicate work. Keep the job ID before continuing.")) clear(); }}>Forget browser record</button>
      <p className="help">Refreshing or closing this page does not cancel server work. This browser remembers one request, including target and column names, until you prepare another search.</p>
    </> : <>
      <fieldset disabled={!ready || !setup?.task || !setup?.metric || storageError || sending}>
        <div className="field-row">
          <div><label htmlFor="strategy">Search strategy</label><select id="strategy" value={strategy} onChange={e => setStrategy(e.target.value)}><option value="mutation_only">Mutation search</option><option value="random">Random search</option></select></div>
          <div><label htmlFor="fits">Maximum fits (2–32)</label><input id="fits" type="number" min="2" max="32" step="1" value={Number.isNaN(fits) ? '' : fits} onChange={e => setFits(e.target.valueAsNumber)} /></div>
        </div>
        <p className="help">30 seconds per fit · 180 seconds per search · No LLM calls. Requires the local macOS/Linux worker.</p>
        <label className="check"><input type="checkbox" checked={confirmed && confirmedSignature === signature} onChange={e => { setConfirmed(e.target.checked); setConfirmedSignature(signature); }} />I confirm the reviewed target, task, metric and feature types, and want to start training.</label>
        <button className="primary" type="button" disabled={!confirmed || confirmedSignature !== signature || !Number.isInteger(fits) || fits < 2 || fits > 32} onClick={start}>Start search <span aria-hidden="true">→</span></button>
      </fieldset>
      {!setup?.task && <p className="help">Review your setup above before starting.</p>}
    </>}
    {error && <p role="alert" className="error">{error}</p>}
    {storageError && <button type="button" onClick={clear}>Clear unreadable browser record (does not cancel jobs)</button>}
  </section>;
}
