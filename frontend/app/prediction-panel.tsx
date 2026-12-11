'use client';
import { useEffect, useRef, useState } from 'react';
import { parseSchema, parsePredictions, type PredictionSchema, type Predictions } from '../lib/prediction-state';

export default function PredictionPanel({jobId, modelId, task, bundleHash, onBusyChange}: {
  jobId: string; modelId: string; task: string; bundleHash: string; onBusyChange: (busy: boolean) => void;
}) {
  const [schema, setSchema] = useState<PredictionSchema | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<Predictions | null>(null);
  const [download, setDownload] = useState('');
  const [version, setVersion] = useState(0);
  const inFlight = useRef(false);
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const response = await fetch(`/api/searches/${jobId}/prediction-schema`, {cache:'no-store', signal:controller.signal});
        if (!response.ok) throw new Error('Cannot load model input columns. Check the API and saved export.');
        const next = parseSchema(await response.json(),jobId,modelId,task,bundleHash);
        if (!controller.signal.aborted) { setSchema(next); setError(''); }
      } catch (e) { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Schema unavailable.'); }
    }
    void load();
    return () => controller.abort();
  }, [jobId,modelId,task,bundleHash,version]);
  useEffect(() => {
    if (!result) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(result,null,2)], {type:'application/json'}));
    // The URL is released on result change or unmount; result data stays in this page only.
    Promise.resolve().then(() => { if (alive.current) setDownload(url); });
    return () => URL.revokeObjectURL(url);
  }, [result]);
  async function predict() {
    if (!schema || !file || !confirmed || inFlight.current) return;
    inFlight.current = true; setBusy(true); onBusyChange(true); setError(''); setResult(null); setDownload('');
    try {
      if (!file.size || file.size > schema.max_bytes || !file.name.toLowerCase().endsWith('.csv')) throw new Error('Choose a nonempty CSV up to 10 MiB.');
      const response = await fetch(`/api/searches/${jobId}/predictions`, {method:'POST',
        headers:{'Content-Type':'text/csv','X-EvoMind-Predict-Confirmed':'true'},body:file,signal:AbortSignal.timeout(135000)});
      if (!response.ok) {
        const body = await response.json();
        throw new Error(typeof body.detail === 'string' ? body.detail : 'Prediction failed. Check the CSV and API.');
      }
      const next = parsePredictions(await response.json(),schema);
      if (alive.current) setResult(next);
    } catch (e) { if (alive.current) setError(e instanceof Error ? e.message : 'Prediction unavailable.'); }
    finally { inFlight.current = false; if (alive.current) {setBusy(false); setConfirmed(false); onBusyChange(false);} }
  }
  return <section className="final-evaluation" aria-labelledby={`predict-${jobId}`}>
    <h3 id={`predict-${jobId}`}>Predict new rows</h3>
    <p className="help">Upload new inputs for this saved model. No training or test scoring. Download results before refreshing; inputs and results are not kept as a prediction history.</p>
    {schema ? <>
      <p className="feature-list"><strong>Required columns:</strong> {schema.feature_columns.join(', ')}</p>
      <p className="help">Exclude the target column “{schema.target_column}”. Column order can differ. Maximum 10,000 rows and 10 MiB.</p>
      <label htmlFor={`predict-file-${jobId}`}>Prediction CSV</label>
      <input id={`predict-file-${jobId}`} type="file" accept=".csv,text/csv" disabled={busy} onChange={e => {setFile(e.target.files?.[0] ?? null);setResult(null);setDownload('');setConfirmed(false);setError('');}} />
      <label className="check"><input type="checkbox" checked={confirmed} disabled={busy || !file} onChange={e => setConfirmed(e.target.checked)} />Use my saved model to predict this CSV.</label>
      <button type="button" className="primary" disabled={!file || !confirmed || busy} onClick={predict}>{busy ? 'Predicting…' : 'Predict rows'}</button>
    </> : <button type="button" onClick={() => setVersion(v => v+1)}>Reload input columns</button>}
    <div role="status" aria-live="polite">{busy && <p>Predicting with the saved model. Allow up to two minutes.</p>}{result && <p>{result.row_count} rows predicted · Training fits: 0 · LLM calls: 0</p>}</div>
    {result && <>
      <div className="results-table-scroll"><table className="results-table">
        <caption>Preview: first {Math.min(20,result.row_count)} rows, in input order</caption>
        <thead><tr><th>Row</th><th>Prediction</th>{task === 'classification' && <th>Predicted-class probability</th>}</tr></thead>
        <tbody>{result.predictions.slice(0,20).map((p,i) => <tr key={i}><td>{i+1}</td><td>{String(p)}</td>{task === 'classification' && <td>{(result.probabilities![i][result.classes!.indexOf(p)]*100).toFixed(2)}%</td>}</tr>)}</tbody>
      </table></div>
      {task === 'classification' && <p className="help">Probabilities are model estimates, not guaranteed accuracy. The JSON includes all class probabilities in its recorded class order.</p>}
      {download && <a className="primary" href={download} download={`evomind-predictions-${jobId}.json`}>Download predictions JSON</a>}
    </>}
    {error && <p className="error" role="alert">{error}</p>}
  </section>;
}
