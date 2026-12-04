'use client';
import { useEffect, useState } from 'react';

type Candidate = { candidate_id: string; model: string; status: string; eligible: boolean; selected: boolean; metrics: Record<string, number> | null };
type Results = { job_id: string; metric: string; direction: string; score_scope: string; best: Candidate; candidates: Candidate[] };
const labels: Record<string, string> = { accuracy: 'Accuracy', f1_macro: 'Macro-F1', rmse: 'RMSE', mae: 'MAE', r2: 'R²' };
const score = (value: number | undefined) => value === undefined ? '—' : value.toLocaleString(undefined, { maximumSignificantDigits: 6 });

export default function SearchResults({ jobId }: { jobId: string }) {
  const [data, setData] = useState<Results | null>(null);
  const [error, setError] = useState('');
  const [version, setVersion] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    async function load() {
      setData(null); setError('');
      try {
        const response = await fetch(`/api/searches/${jobId}/results`, { cache: 'no-store', signal: controller.signal });
        const value = await response.json();
        if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Results unavailable.');
        if (value.job_id !== jobId || value.score_scope !== 'validation' || !Array.isArray(value.candidates) || !value.best) throw new Error('Unexpected results response.');
        if (active) setData(value);
      } catch (e) {
        if (active) setError(e instanceof Error ? e.message : 'Results unavailable.');
      }
    }
    void load();
    return () => { active = false; controller.abort(); };
  }, [jobId, version]);
  if (error) return <div role="alert"><p className="error">{error}</p><button className="text-button" type="button" onClick={() => setVersion(v => v + 1)}>Retry loading results</button></div>;
  if (!data) return <p role="status">Loading validation results…</p>;
  const metric = labels[data.metric] ?? data.metric;
  return <section className="search-results" aria-label="Validation results">
    <h3>Selected model: {data.best.model.replaceAll('_', ' ')}</h3>
    <p><strong>Validation {metric}: {score(data.best.metrics?.[data.metric])}</strong></p>
    <p className="help">{data.direction === 'minimize' ? 'Lower' : 'Higher'} is better. These scores guided model selection; they are not reserved-test performance. No model has been exported by this search.</p>
    <div className="results-table-scroll">
      <table className="results-table">
        <caption>Measured candidates — eligible candidates sorted by validation {metric}</caption>
        <thead><tr><th scope="col">Model</th><th scope="col">Outcome</th><th scope="col">Validation {metric}</th></tr></thead>
        <tbody>{data.candidates.map(c => <tr key={c.candidate_id}>
          <td>{c.model.replaceAll('_', ' ')}{c.selected && <strong> · Selected</strong>}<small className="candidate-id">{c.candidate_id.slice(0, 12)}</small></td>
          <td>{c.status === 'failed' ? 'Failed' : c.eligible ? 'Eligible' : 'Not converged'}</td>
          <td>{score(c.metrics?.[data.metric])}</td>
        </tr>)}</tbody>
      </table>
    </div>
  </section>;
}
