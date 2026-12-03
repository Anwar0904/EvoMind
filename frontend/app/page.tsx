import Link from 'next/link';
import CsvUpload from './csv-upload';
import { apiBase } from '@/lib/dataset-proxy';

export default async function Home() {
  let connected = false;
  try {
    const response = await fetch(`${apiBase()}/api/v1/health`, { cache: 'no-store', signal: AbortSignal.timeout(3000) });
    connected = response.ok && (await response.json()).status === 'healthy';
  } catch { /* The form remains usable if the API starts after page load. */ }
  return <main className="shell">
    <header className="topbar"><Link className="brand" href="/" aria-label="EvoMind home"><span className="brand-mark" aria-hidden="true">E</span>EvoMind</Link><span className="local-label">LOCAL WORKSPACE</span><span className={`connection ${connected ? 'connected' : ''}`}><span aria-hidden="true">●</span> API {connected ? 'connected' : 'unavailable'}</span></header>
    <section className="intro"><p className="eyebrow">DATA → DISCOVERY</p><h1>Every model starts<br />with a good question.</h1><p className="intro-copy">Upload your dataset. Choose what to predict.<br className="desktop-break" /> Review the setup before you move to training.</p></section>
    <CsvUpload />
    <footer><span>EvoMind / CSV setup</span><span>Classification & regression</span></footer>
  </main>;
}
