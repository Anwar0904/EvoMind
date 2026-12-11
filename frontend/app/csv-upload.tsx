'use client';

import SearchPanel from './search-panel';
import { useState, type FormEvent } from 'react';

type Task = 'classification' | 'regression';
type Dataset = { dataset_id: string; sha256: string; columns: string[]; row_count: number; size_bytes: number };
type Setup = {
  target: string; task: Task | null; metric: string | null; metric_direction: string | null;
  numeric_columns: string[]; categorical_columns: string[]; notes: string[];
  advice: { reason: string; unique_count: number };
};
const metrics = { classification: ['f1_macro', 'accuracy'], regression: ['rmse', 'mae', 'r2'] };
const labels: Record<string, string> = { f1_macro: 'Macro-F1', accuracy: 'Accuracy', rmse: 'RMSE', mae: 'MAE', r2: 'R²' };

async function responseJSON(response: Response) {
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Request failed. Please check your selections.');
  return data;
}

export default function CsvUpload() {
  const [searchLocked, setSearchLocked] = useState(true);
  const [file, setFile] = useState<File | null>(null);
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [target, setTarget] = useState('');
  const [task, setTask] = useState<Task | ''>('');
  const [metric, setMetric] = useState('');
  const [numeric, setNumeric] = useState<string[] | null>(null);
  const [setup, setSetup] = useState<Setup | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const invalidate = () => { setSetup(null); setError(''); setNotice(''); };

  async function upload(event: FormEvent) {
    event.preventDefault();
    if (!file || busy) return;
    if (!file.size || file.size > 10 * 1024 * 1024) { setError('Choose a nonempty CSV file no larger than 10 MiB.'); return; }
    setBusy('Uploading and validating…'); setError(''); setNotice('');
    try {
      const data: Dataset = await responseJSON(await fetch('/api/datasets', {
        method: 'POST', headers: { 'Content-Type': 'text/csv' }, body: file,
      }));
      setDataset(data); setTarget(''); setTask(''); setMetric(''); setNumeric(null); setSetup(null);
      setNotice('Upload complete. Choose the column you want to predict.');
    } catch (e) { setError(e instanceof Error ? e.message : 'Upload failed. Check your connection.'); }
    finally { setBusy(''); }
  }

  async function review(event: FormEvent) {
    event.preventDefault();
    if (!dataset || !target || busy) return;
    setBusy('Reviewing your setup…'); setError(''); setSetup(null); setNotice('');
    try {
      const data: Setup = await responseJSON(await fetch(`/api/datasets/${dataset.dataset_id}/setup`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target, ...(task ? { task } : {}), ...(metric ? { metric } : {}),
          ...(numeric !== null ? { numeric_columns: numeric } : {}) }),
      }));
      setSetup(data);
      setNotice(data.task ? 'Setup reviewed. No training has started.' : 'Choose Classification or Regression, then review again.');
    } catch (e) { setError(e instanceof Error ? e.message : 'Setup could not be reviewed.'); }
    finally { setBusy(''); }
  }

  async function remove() {
    if (!dataset || busy) return;
    setBusy('Removing upload…'); setError(''); setNotice('');
    try {
      const response = await fetch(`/api/datasets/${dataset.dataset_id}`, { method: 'DELETE' });
      if (!response.ok && response.status !== 404) await responseJSON(response);
      setDataset(null); setFile(null); setSetup(null); setTarget(''); setTask(''); setMetric(''); setNumeric(null);
      setNotice('Upload removed. Your original file is unchanged.');
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not remove the upload.'); }
    finally { setBusy(''); }
  }

  return <div className="workspace-grid">
    <div className="form-stack">
      <section className="panel" aria-labelledby="upload-title">
        <div className="section-heading"><span className="step">01</span><div><h2 id="upload-title">Bring your data</h2><p>Start with a CSV from your computer.</p></div></div>
        {!dataset ? <form onSubmit={upload}>
          <label className="file-picker" htmlFor="csv-file"><span className="file-icon" aria-hidden="true">↥</span><strong>Choose a CSV file</strong><span>UTF-8 · Up to 10 MiB · Up to 100,000 rows</span>
            <input id="csv-file" type="file" accept=".csv,text/csv" required disabled={!!busy || searchLocked}
              onChange={e => { setFile(e.target.files?.[0] ?? null); setError(''); }} />
          </label>
          <button className="primary" type="submit" disabled={!file || !!busy || searchLocked}>Upload CSV <span aria-hidden="true">→</span></button>
        </form> : <div>
          <div className="uploaded"><div><strong className="wrap">{file?.name ?? 'Uploaded CSV'}</strong><p>{dataset.row_count.toLocaleString()} rows · {dataset.columns.length} columns · {(dataset.size_bytes / 1024).toFixed(1)} KiB</p></div><span className="badge">Uploaded</span></div>
          <p className="dataset-id">Dataset ID: {dataset.dataset_id}</p>
          <button type="button" className="text-button" onClick={remove} disabled={!!busy || searchLocked}>Remove uploaded copy</button>
        </div>}
      </section>

      <section className={`panel ${!dataset ? 'waiting' : ''}`} aria-labelledby="setup-title">
        <div className="section-heading"><span className="step">02</span><div><h2 id="setup-title">Define your prediction</h2><p>Choose a target, then review EvoMind’s suggestions.</p></div></div>
        {!dataset ? <p className="empty-note">Upload a CSV to see its columns here.</p> : <form onSubmit={review}>
          <fieldset disabled={!!busy || searchLocked}>
            <label htmlFor="target">What do you want to predict?</label>
            <select id="target" required value={target} onChange={e => { setTarget(e.target.value); setTask(''); setMetric(''); setNumeric(null); invalidate(); }}>
              <option value="">Select a target column</option>{dataset.columns.map(n => <option key={n} value={n}>{n}</option>)}
            </select>
            <div className="field-row">
              <div><label htmlFor="task">Prediction task</label><select id="task" value={task} onChange={e => { setTask(e.target.value as Task | ''); setMetric(''); invalidate(); }}>
                <option value="">Suggest from my target</option><option value="classification">Classification — categories</option><option value="regression">Regression — numbers</option>
              </select></div>
              <div><label htmlFor="metric">Validation metric</label><select id="metric" value={metric} disabled={!task} onChange={e => { setMetric(e.target.value); invalidate(); }}>
                <option value="">Recommended metric</option>{task && metrics[task].map(m => <option key={m} value={m}>{labels[m]}</option>)}
              </select></div>
            </div>
            <p className="help">Numeric labels can represent categories or measurements. Choose the task that matches their meaning.</p>
            {target && <details className="advanced"><summary>Review feature types</summary>
              <label className="check"><input type="checkbox" checked={numeric !== null} onChange={e => { setNumeric(e.target.checked ? (setup?.numeric_columns ?? []) : null); invalidate(); }} />Choose numeric columns manually</label>
              <p className="help">Unchecked features are categorical. Leave manual selection off for automatic typing.</p>
              {numeric !== null && <div className="feature-checks">{dataset.columns.filter(n => n !== target).map(n => <label className="check wrap" key={n}><input type="checkbox" checked={numeric.includes(n)} onChange={e => { setNumeric(e.target.checked ? [...numeric, n] : numeric.filter(v => v !== n)); invalidate(); }} />{n}</label>)}</div>}
            </details>}
            <button className="primary" type="submit" disabled={!target}>Review setup <span aria-hidden="true">→</span></button>
          </fieldset>
        </form>}
      </section>
      <SearchPanel dataset={dataset} setup={setup} onLockedChange={setSearchLocked} />
      <div aria-live="polite" role="status">{!searchLocked && (busy || notice) ? <p className="notice">{busy || notice}</p> : null}</div>
      {error && <p className="error" role="alert">{error}</p>}
    </div>

    <aside className="panel review-panel" aria-labelledby="review-title">
      <div className="eyebrow">YOUR SETUP</div><h2 id="review-title">A clear starting point</h2>
      {!setup ? <div className="review-empty"><span aria-hidden="true">◎</span><p>Your task, metric, and feature types will appear here after review.</p></div> : <>
        <dl className="summary-list"><div><dt>Target</dt><dd className="wrap">{setup.target}</dd></div><div><dt>Task</dt><dd>{setup.task ?? 'Choose a task'}</dd></div><div><dt>Optimize</dt><dd>{setup.metric ? labels[setup.metric] : 'Not selected'}{setup.metric_direction && <small>{setup.metric_direction === 'minimize' ? 'Lower is better' : 'Higher is better'}</small>}</dd></div></dl>
        <p className="advice">{setup.advice.reason}</p>
        <h3>Numeric features <span>{setup.numeric_columns.length}</span></h3><p className="feature-list">{setup.numeric_columns.join(', ') || 'None'}</p>
        <h3>Categorical features <span>{setup.categorical_columns.length}</span></h3><p className="feature-list">{setup.categorical_columns.join(', ') || 'None'}</p>
        {setup.notes.length > 0 && <ul className="notes">{setup.notes.map((n, i) => <li key={i}>{n.replace('use --numeric-columns to override', 'use manual feature selection to override')}</li>)}</ul>}
      </>}
      <div className="scope-note"><strong>Review first, then confirm your search</strong><p>Review does not start training. Search uses development data; final evaluation requires separate confirmation after search. After final evaluation, export and download your model here.</p></div>
      <p className="retention">Uploads stay on the API server until removed. Refreshing this page resets the form, but does not delete an upload.</p>
    </aside>
  </div>;
}
