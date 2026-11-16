import type { ReactNode } from "react";
import LandingNavigation from "@/components/landing-navigation";
import { getSession } from "@/lib/session";

type IconName = "search" | "feedback" | "evidence" | "generate" | "evaluate" | "guide";

function Icon({ name, className = "" }: { name: IconName; className?: string }) {
  const common = {
    viewBox: "0 0 48 48",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.5,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    className,
    "aria-hidden": true as const,
  };

  const art: Record<IconName, ReactNode> = {
    search: <><path d="m24 5 17 10v18L24 43 7 33V15L24 5Z" /><path d="m7 15 17 10 17-10M24 25v18" /><circle cx="24" cy="15" r="3" /><circle cx="14" cy="31" r="2" /><circle cx="34" cy="31" r="2" /></>,
    feedback: <><rect x="7" y="8" width="27" height="23" rx="5" /><path d="M15 31v7l8-7M14 17h13M14 22h8" /><path d="M34 17h5a3 3 0 0 1 3 3v14a3 3 0 0 1-3 3h-7" /><circle cx="28" cy="17" r="1" fill="currentColor" /></>,
    evidence: <><path d="M10 7h19l9 9v25H10V7Z" /><path d="M29 7v10h9M16 24h16M16 30h16M16 36h9" /><circle cx="34" cy="34" r="8" fill="#20232B" /><path d="m31 34 2 2 4-5" /></>,
    generate: <><circle cx="11" cy="24" r="4" /><circle cx="37" cy="12" r="4" /><circle cx="37" cy="36" r="4" /><path d="m15 22 18-8M15 26l18 8" /><circle cx="24" cy="24" r="5" fill="#20232B" /><path d="M24 21v6M21 24h6" /></>,
    evaluate: <><path d="M8 39V9M8 39h33" /><path d="m13 32 8-9 7 4 12-14" /><circle cx="13" cy="32" r="2" fill="currentColor" /><circle cx="21" cy="23" r="2" fill="currentColor" /><circle cx="28" cy="27" r="2" fill="currentColor" /><circle cx="40" cy="13" r="2" fill="currentColor" /></>,
    guide: <><path d="M8 24h10M30 24h10M24 8v10M24 30v10" /><circle cx="24" cy="24" r="8" /><circle cx="8" cy="24" r="3" /><circle cx="40" cy="24" r="3" /><circle cx="24" cy="8" r="3" /><circle cx="24" cy="40" r="3" /><path d="m20 24 3 3 5-6" /></>,
  };

  return <svg {...common}>{art[name]}</svg>;
}

function NodeMark({ tone = "blue" }: { tone?: "blue" | "amber" }) {
  return (
    <span className={`node-mark node-mark-${tone}`} aria-hidden="true">
      <span />
      <span />
      <span />
    </span>
  );
}

function EvolutionSpace() {
  return (
    <div className="evolution-space" role="img" aria-label="Conceptual research visualization: a tabular dataset feeds candidate machine-learning pipelines, evaluations are recorded as structured experiment history, and that feedback informs LLM-guided modifications for a later generation.">
      <div className="space-heading">
        <div>
          <p className="eyebrow"><span className="eyebrow-dot" /> EVO MIND / SEARCH SPACE</p>
          <h2>Evolution space</h2>
        </div>
        <span className="concept-tag">Conceptual research visualization</span>
      </div>

      <div className="space-diagram">
        <svg className="space-wires" viewBox="0 0 1120 360" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <marker id="wire-arrow" markerWidth="7" markerHeight="7" refX="5" refY="3.5" orient="auto"><path d="M0 0 7 3.5 0 7" fill="none" stroke="#7186FF" strokeWidth="1.2" /></marker>
            <marker id="wire-arrow-amber" markerWidth="7" markerHeight="7" refX="5" refY="3.5" orient="auto"><path d="M0 0 7 3.5 0 7" fill="none" stroke="#E3B45D" strokeWidth="1.2" /></marker>
          </defs>
          <path d="M155 96H265M470 96H585M790 96H934" markerEnd="url(#wire-arrow)" />
          <path d="M1018 138v120H705" markerEnd="url(#wire-arrow-amber)" />
          <path d="M535 294H173V138" markerEnd="url(#wire-arrow)" />
        </svg>

        <div className="space-node dataset-node">
          <div className="node-title"><NodeMark /><span>Dataset</span><span className="node-index">01</span></div>
          <div className="dataset-grid" aria-hidden="true"><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /></div>
          <p>Tabular data<br /><span>classification or regression</span></p>
        </div>

        <div className="candidate-node">
          <div className="node-title"><NodeMark /><span>Candidate pipelines</span><span className="node-index">02</span></div>
          <div className="candidate-stack">
            <div className="mini-pipeline"><span>Impute</span><i /><span>Scale</span><i /><b>Model A</b></div>
            <div className="mini-pipeline selected"><span>Impute</span><i /><span>Encode</span><i /><b>Model B</b></div>
            <div className="mini-pipeline"><span>Transform</span><i /><span>Scale</span><i /><b>Model C</b></div>
          </div>
        </div>

        <div className="space-node evaluate-node">
          <div className="node-title"><NodeMark tone="amber" /><span>Evaluate</span><span className="node-index">03</span></div>
          <div className="eval-lines" aria-hidden="true"><span /><span /><span /></div>
          <p>Evaluation dimensions<br /><span>performance · cost · reliability</span></p>
        </div>

        <div className="space-node history-node">
          <div className="node-title"><NodeMark tone="amber" /><span>Experiment history</span><span className="node-index">04</span></div>
          <div className="history-records">
            <div><span className="record-dot" /><code>pipeline configuration</code><span>record field</span></div>
            <div><span className="record-dot record-dot-amber" /><code>evaluation context</code><span>feedback field</span></div>
          </div>
        </div>

        <div className="space-node guidance-node">
          <div className="node-title"><NodeMark /><span>Guidance</span><span className="node-index">05</span></div>
          <div className="guidance-content"><span className="guidance-glyph">λ</span><p>Structured feedback<br /><span>informs a new candidate</span></p></div>
        </div>

        <div className="next-generation"><span className="next-arrow">↗</span><span>Next generation</span></div>
      </div>

      <div className="space-legend"><span><i className="legend-blue" /> Evolutionary search</span><span><i className="legend-amber" /> Experiment feedback</span><span>Illustrative workflow · not live run data</span></div>
    </div>
  );
}

function PipelineConstruction() {
  return (
    <div className="pipeline-visual" role="img" aria-label="Illustration of multiple valid preprocessing and estimator combinations forming candidate pipelines.">
      <div className="pipeline-label">VALID CONFIGURATION SPACE</div>
      <div className="pipeline-branch"><div className="pipeline-source"><span>Dataset</span><small>structured input</small></div>
        <div className="pipeline-paths">
          <div className="pipeline-row"><span>Impute</span><b /><span>Scale</span><b /><strong>Estimator A</strong></div>
          <div className="pipeline-row pipeline-row-active"><span>Impute</span><b /><span>Encode</span><b /><strong>Estimator B</strong></div>
          <div className="pipeline-row"><span>Transform</span><b /><span>Scale</span><b /><strong>Estimator C</strong></div>
        </div>
      </div>
      <div className="pipeline-caption"><span className="caption-dot" /> Candidate pipelines are assembled from valid components</div>
    </div>
  );
}

function FeedbackVisual() {
  return (
    <div className="feedback-visual" role="img" aria-label="Illustration showing evaluated candidate records and structured observations informing an LLM-guided candidate modification.">
      <div className="feedback-history">
        <div className="visual-label"><span className="eyebrow-dot amber-dot" /> ILLUSTRATIVE RECORD FIELDS</div>
        <div className="feedback-row"><span className="row-number">01</span><div><strong>Candidate evaluation</strong><small>Validation observations</small></div><span className="row-state">example</span></div>
        <div className="feedback-row"><span className="row-number">02</span><div><strong>Search context</strong><small>Configuration and outcome</small></div><span className="row-state">example</span></div>
      </div>
      <div className="feedback-connector" aria-hidden="true"><span>structured context</span><i>→</i></div>
      <div className="feedback-guide"><div className="guide-orbit" aria-hidden="true"><span>λ</span><i /><i /><i /></div><div><div className="visual-label">LLM GUIDANCE</div><p>Propose a modified candidate</p><small>Grounded in prior experiment feedback</small></div></div>
    </div>
  );
}

const pillars: { icon: IconName; number: string; title: string; text: string }[] = [
  { icon: "search", number: "01", title: "Structured pipeline search", text: "Explore valid combinations of preprocessing, transformations, and estimators inside a defined search space." },
  { icon: "feedback", number: "02", title: "Experiment-aware guidance", text: "Use structured feedback from prior evaluations to inform how candidate pipelines are modified." },
  { icon: "evidence", number: "03", title: "Evidence-driven evaluation", text: "Study predictive performance, search efficiency, candidate reliability, and computational cost." },
];

const loopSteps: { icon: IconName; number: string; title: string; text: string; visual: string }[] = [
  { icon: "generate", number: "01 / GENERATE", title: "Build candidate pipelines", text: "Create candidates from valid combinations in the configured search space.", visual: "branch" },
  { icon: "evaluate", number: "02 / EVALUATE", title: "Record each evaluation", text: "Evaluate candidates under consistent conditions and retain structured outcomes.", visual: "chart" },
  { icon: "guide", number: "03 / GUIDE", title: "Inform the next generation", text: "Use experiment history to guide candidate changes, then continue the search.", visual: "feedback" },
];

const metrics = [
  { number: "01", title: "Predictive performance", text: "Compare predictive quality on the defined evaluation data." },
  { number: "02", title: "Search efficiency", text: "Measure how candidate discovery progresses within the search budget." },
  { number: "03", title: "Computational and LLM cost", text: "Account for the additional computation and model calls used for guidance." },
  { number: "04", title: "Reliability and search behavior", text: "Inspect candidate validity, repeatability, and how the search space is explored." },
];

function SectionKicker({ children }: { children: ReactNode }) {
  return <p className="section-kicker"><span />{children}</p>;
}

function PillarCard({ icon, number, title, text }: (typeof pillars)[number]) {
  return <article className="pillar-card"><div className="pillar-card-top"><Icon name={icon} className="pillar-icon" /><span>{number}</span></div><h3>{title}</h3><p>{text}</p></article>;
}

export default async function Home() {
  const user = await getSession();

  return (
    <main id="top" className="ev-landing">
      <a className="skip-link" href="#main-content">Skip to content</a>
      <LandingNavigation user={user} />

      <div id="main-content">
        <section className="landing-hero" aria-labelledby="hero-title">
          <div className="hero-halo" aria-hidden="true" />
          <div className="hero-copy">
            <p className="hero-kicker"><span className="status-mark" /> A FRAMEWORK FOR EXPERIMENT-AWARE SEARCH</p>
            <h1 id="hero-title">Let <span>better ML pipelines</span> emerge.</h1>
            <p className="hero-description">EvoMind explores whether experiment-aware LLM guidance can help evolutionary search discover stronger supervised machine-learning pipelines within a controlled computational budget.</p>
            <div className="hero-actions"><a className="button button-primary" href="#framework">Explore the framework <span aria-hidden="true">↘</span></a><a className="button button-secondary" href="#research">Understand the research <span aria-hidden="true">→</span></a></div>
            <p className="hero-footnote"><span className="footnote-rule" /> Research framework · supervised tabular classification and regression</p>
          </div>
          <div className="hero-art"><EvolutionSpace /></div>
          <a className="hero-scroll" href="#framework"><span className="scroll-line" />SCROLL TO EXPLORE</a>
        </section>

        <section id="framework" className="section-wrap pillars-section" aria-labelledby="pillars-title">
          <div className="section-intro section-intro-split"><div><SectionKicker>THE FRAMEWORK</SectionKicker><h2 id="pillars-title">Search, learn, <span>evolve.</span></h2></div><p>Three connected ideas shape the EvoMind research framework: a defined space of valid pipelines, evidence from each experiment, and a measured comparison of how guidance changes the search.</p></div>
          <div className="pillars-grid">{pillars.map((pillar) => <PillarCard key={pillar.number} {...pillar} />)}</div>
        </section>

        <section id="workflow" className="section-wrap workflow-section" aria-labelledby="workflow-title">
          <div className="section-intro"><SectionKicker>THE EVOLUTIONARY LOOP</SectionKicker><h2 id="workflow-title">An evolutionary search <span>guided by evidence.</span></h2><p>Each generation is evaluated, recorded, and used to inform the next search step. Experiment history provides context for candidate modification.</p></div>
          <div className="loop-grid">{loopSteps.map((step) => <article className="loop-card" key={step.number}><div className={`loop-art loop-art-${step.visual}`} aria-hidden="true"><Icon name={step.icon} className="loop-icon" /><span className="loop-art-line" /><span className="loop-art-node loop-art-node-a" /><span className="loop-art-node loop-art-node-b" /><span className="loop-art-node loop-art-node-c" /></div><p className="card-index">{step.number}</p><h3>{step.title}</h3><p className="card-copy">{step.text}</p></article>)}</div>
          <div className="loop-caption"><span className="caption-symbol">↻</span><span>The loop describes the research workflow; it is not a live run or a promise of improved outcomes.</span></div>
        </section>

        <section className="showcase-section" aria-labelledby="search-space-title">
          <div className="showcase-panel search-showcase">
            <div className="showcase-copy"><SectionKicker>01 / CANDIDATE SPACE</SectionKicker><h2 id="search-space-title">Explore more than one possible pipeline.</h2><p>Candidate pipelines are assembled from valid combinations of preprocessing steps and estimators for supervised tabular classification or regression.</p><a href="#methodology" className="text-link">How the search is compared <span aria-hidden="true">→</span></a></div>
            <PipelineConstruction />
          </div>
          <div className="support-grid"><article><span className="support-index">A</span><div><h3>Candidate generation</h3><p>Propose pipeline configurations within a defined search space.</p></div></article><article><span className="support-index">B</span><div><h3>Pipeline validation</h3><p>Keep the exploration focused on valid, evaluable configurations.</p></div></article><article><span className="support-index">C</span><div><h3>Evolutionary selection</h3><p>Use evaluation feedback to shape subsequent search generations.</p></div></article></div>
        </section>

        <section className="showcase-section feedback-section" aria-labelledby="feedback-title">
          <div className="showcase-panel feedback-showcase">
            <div className="showcase-copy"><SectionKicker>02 / EXPERIMENT FEEDBACK</SectionKicker><h2 id="feedback-title">Turn experiment history into search guidance.</h2><p>Structured outcomes from prior evaluations can provide context for LLM-guided modifications to future candidates. The research asks when that guidance helps—and what it costs.</p><a href="#research" className="text-link">See the research question <span aria-hidden="true">→</span></a></div>
            <FeedbackVisual />
          </div>
          <div className="support-grid"><article><span className="support-index">A</span><div><h3>Experiment history</h3><p>Keep candidate configurations connected to their evaluation evidence.</p></div></article><article><span className="support-index">B</span><div><h3>LLM-guided modification</h3><p>Use prior observations as context for proposing a candidate change.</p></div></article><article><span className="support-index">C</span><div><h3>Next-generation exploration</h3><p>Return modified candidates to evolutionary search for evaluation.</p></div></article></div>
        </section>

        <section id="research" className="research-section" aria-labelledby="research-title">
          <div className="section-wrap">
            <div className="section-intro research-intro"><SectionKicker>THE RESEARCH QUESTION</SectionKicker><h2 id="research-title">Better search must <span>prove its value.</span></h2><p>Can experiment-aware LLM guidance improve evolutionary pipeline search enough to justify its additional computational cost?</p></div>
            <div className="comparison-grid">
              <article className="comparison-card baseline-card"><div className="comparison-top"><span className="comparison-letter">A</span><span className="comparison-tag">BASELINE</span></div><h3>Unguided evolution</h3><p>Evolutionary search proceeds without LLM feedback, providing a baseline for comparison.</p><div className="comparison-flow" aria-label="Candidate generation then evaluation"><span>Generate</span><i>→</i><span>Evaluate</span><i>→</i><span>Continue</span></div></article>
              <article className="comparison-card guided-card"><div className="comparison-top"><span className="comparison-letter">B</span><span className="comparison-tag">PROPOSED GUIDANCE</span></div><h3>LLM-guided evolution</h3><p>Evolutionary search uses structured experiment feedback to inform candidate modifications.</p><div className="comparison-flow" aria-label="Candidate generation, evaluation, feedback, and guidance"><span>Generate</span><i>→</i><span>Evaluate</span><i>→</i><span className="flow-emphasis">Guide</span></div></article>
            </div>
            <div id="methodology" className="methodology-strip"><div><SectionKicker>COMPARISON PRINCIPLES</SectionKicker><h3>Keep the evidence fair.</h3></div><ol><li><span>01</span>Matched computational budgets</li><li><span>02</span>Consistent search and evaluation conditions</li><li><span>03</span>Repeated experimental runs</li><li><span>04</span>Feedback ablation studies</li><li><span>05</span>Transparent performance and cost analysis</li></ol></div>
          </div>
        </section>

        <section className="section-wrap measures-section" aria-labelledby="measures-title">
          <div className="section-intro section-intro-split"><div><SectionKicker>WHAT WE MEASURE</SectionKicker><h2 id="measures-title">More than a score.</h2></div><p>Research outcomes need to account for both what the search discovers and the resources required to discover it.</p></div>
          <div className="measure-grid">{metrics.map((metric, index) => <article className="measure-card" key={metric.number}><span className="measure-number">{metric.number}</span><div className={`measure-glyph measure-glyph-${index + 1}`} aria-hidden="true"><span /><span /><span /><span /></div><h3>{metric.title}</h3><p>{metric.text}</p></article>)}</div>
        </section>

        <section className="final-cta" aria-labelledby="final-title"><div className="cta-orbit cta-orbit-one" aria-hidden="true" /><div className="cta-orbit cta-orbit-two" aria-hidden="true" /><div className="cta-content"><SectionKicker>EVOMIND / RESEARCH FRAMEWORK</SectionKicker><h2 id="final-title">Every generation brings <span>a better question.</span></h2><p>Explore how evolutionary search and experiment-aware guidance can shape the discovery of machine-learning pipelines.</p><a className="button button-primary" href="#methodology">Explore the research methodology <span aria-hidden="true">→</span></a></div></section>
      </div>

      <footer className="site-footer"><div className="footer-main"><div className="footer-brand"><a className="footer-wordmark" href="#top"><span className="brand-glyph" aria-hidden="true"><i /><i /><i /><i /></span>EvoMind</a><p>An LLM-guided evolutionary framework for studying machine-learning pipeline discovery and optimization.</p><span className="footer-meta">SUPERVISED TABULAR ML · RESEARCH FRAMEWORK</span></div><div className="footer-links"><div><h2>Explore</h2><a href="#top">Overview</a><a href="#workflow">Workflow</a></div><div><h2>Research</h2><a href="#research">Research question</a><a href="#methodology">Methodology</a></div><div><h2>Framework</h2><a href="#framework">Search pillars</a><a href="#measures-title">What we measure</a></div></div></div><div className="footer-bottom"><span>EVOMIND</span><span>Conceptual workflow shown for research communication. Results are not implied.</span><a href="#top">Back to top ↑</a></div></footer>
    </main>
  );
}
