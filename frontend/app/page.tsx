import Link from "@/components/app-link";

import { getSession } from "@/lib/session";

/* ------------------------------------------------------------------ */
/* Logo                                                                */
/* ------------------------------------------------------------------ */

function LogoMark() {
  return (
    <div className="relative flex h-10 w-10 items-center justify-center rounded-xl border border-violet-400/40 bg-violet-500/10 shadow-[0_0_28px_rgba(124,58,237,0.35)]">
      <svg
        viewBox="0 0 32 32"
        fill="none"
        className="h-7 w-7"
        aria-hidden="true"
      >
        <defs>
          <linearGradient
            id="brainGradient"
            x1="5"
            y1="5"
            x2="27"
            y2="27"
            gradientUnits="userSpaceOnUse"
          >
            <stop stopColor="#B05CFF" />
            <stop offset="1" stopColor="#2D9BFF" />
          </linearGradient>
        </defs>

        {/* left lobe */}
        <path
          d="M15 6c-3 0-5 2-5 4.5-2 .5-3.5 2.2-3.5 4.3 0 1.4.6 2.5 1.6 3.3-.2 2.7 1.8 4.6 4.2 4.6.8 0 1.7-.2 2.7-.8V6Z"
          stroke="url(#brainGradient)"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
        {/* right lobe */}
        <path
          d="M17 6c3 0 5 2 5 4.5 2 .5 3.5 2.2 3.5 4.3 0 1.4-.6 2.5-1.6 3.3.2 2.7-1.8 4.6-4.2 4.6-.8 0-1.7-.2-2.7-.8V6Z"
          stroke="url(#brainGradient)"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
        {/* circuit lines */}
        <path
          d="M10.5 11h3M9 15h4.5M11 19h2.5M18.5 11h3M18.5 15H23M18.5 19H21"
          stroke="url(#brainGradient)"
          strokeWidth="1.1"
          strokeLinecap="round"
          opacity=".85"
        />
        <circle cx="10" cy="11" r="1" fill="#B05CFF" />
        <circle cx="22" cy="11" r="1" fill="#4D8DFF" />
        <circle cx="9" cy="15" r="1" fill="#B05CFF" />
        <circle cx="23" cy="15" r="1" fill="#4D8DFF" />
      </svg>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Isometric glass layers (right side hero visual)                     */
/* ------------------------------------------------------------------ */

type Slab = {
  cy: number; // centre of top face
  hw: number; // half width of the rhombus
  t: number; // slab thickness
  from: string;
  to: string;
  sideFrom: string;
  sideTo: string;
  stroke: string;
};

// Drawn bottom -> top so upper layers sit over lower ones.
const slabs: Slab[] = [
  {
    cy: 262,
    hw: 184,
    t: 16,
    from: "#6a3dff",
    to: "#9b3dff",
    sideFrom: "#5b2fe0",
    sideTo: "#3a1a99",
    stroke: "rgba(196,160,255,0.65)",
  },
  {
    cy: 205,
    hw: 156,
    t: 16,
    from: "#5a4bff",
    to: "#8a47ff",
    sideFrom: "#4a3cdc",
    sideTo: "#2e2299",
    stroke: "rgba(180,170,255,0.65)",
  },
  {
    cy: 150,
    hw: 128,
    t: 16,
    from: "#4a6dff",
    to: "#6f55ff",
    sideFrom: "#3b58e0",
    sideTo: "#2a3a99",
    stroke: "rgba(170,190,255,0.7)",
  },
  {
    cy: 95,
    hw: 100,
    t: 30,
    from: "#6f9bff",
    to: "#5b6bff",
    sideFrom: "#4a78f0",
    sideTo: "#3347b8",
    stroke: "rgba(200,220,255,0.85)",
  },
];

function rhombus(cx: number, cy: number, hw: number, hh: number) {
  return `${cx},${cy - hh} ${cx + hw},${cy} ${cx},${cy + hh} ${cx - hw},${cy}`;
}

function IntelligenceVisual() {
  const cx = 200;

  return (
    <div className="relative mx-auto aspect-[400/390] w-full max-w-[470px]">
      {/* ambient glows */}
      <div className="absolute left-1/2 top-[58%] h-[60%] w-[75%] -translate-x-1/2 -translate-y-1/2 rounded-full bg-violet-600/30 blur-[80px]" />
      <div className="absolute left-[55%] top-[25%] h-[35%] w-[45%] -translate-x-1/2 -translate-y-1/2 rounded-full bg-blue-500/20 blur-[60px]" />

      <svg
        viewBox="0 0 400 390"
        fill="none"
        className="relative h-full w-full drop-shadow-[0_0_28px_rgba(99,102,241,0.45)]"
        aria-hidden="true"
      >
        <defs>
          {slabs.map((s, i) => (
            <g key={i}>
              <linearGradient id={`top-${i}`} x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stopColor={s.from} stopOpacity="0.85" />
                <stop offset="1" stopColor={s.to} stopOpacity="0.8" />
              </linearGradient>
              <linearGradient id={`side-${i}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor={s.sideFrom} stopOpacity="0.95" />
                <stop offset="1" stopColor={s.sideTo} stopOpacity="0.95" />
              </linearGradient>
            </g>
          ))}
        </defs>

        {/* faint outer ring under the stack */}
        <polygon
          points={rhombus(cx, 276, 196, 102)}
          stroke="rgba(167,139,250,0.28)"
          strokeWidth="1"
        />

        {slabs.map((s, i) => {
          const hh = s.hw * 0.52;
          return (
            <g key={i}>
              {/* left side */}
              <polygon
                points={`${cx - s.hw},${s.cy} ${cx},${s.cy + hh} ${cx},${
                  s.cy + hh + s.t
                } ${cx - s.hw},${s.cy + s.t}`}
                fill={`url(#side-${i})`}
                stroke={s.stroke}
                strokeWidth="1"
                strokeLinejoin="round"
              />
              {/* right side */}
              <polygon
                points={`${cx + s.hw},${s.cy} ${cx},${s.cy + hh} ${cx},${
                  s.cy + hh + s.t
                } ${cx + s.hw},${s.cy + s.t}`}
                fill={`url(#side-${i})`}
                fillOpacity="0.85"
                stroke={s.stroke}
                strokeWidth="1"
                strokeLinejoin="round"
              />
              {/* top face */}
              <polygon
                points={rhombus(cx, s.cy, s.hw, hh)}
                fill={`url(#top-${i})`}
                stroke={s.stroke}
                strokeWidth="1.5"
                strokeLinejoin="round"
              />
              {/* inner glass outline */}
              <polygon
                points={rhombus(cx, s.cy, s.hw * 0.86, hh * 0.86)}
                stroke="rgba(255,255,255,0.18)"
                strokeWidth="1"
                strokeLinejoin="round"
              />
            </g>
          );
        })}
      </svg>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Flowing wave lines behind the visual                                */
/* ------------------------------------------------------------------ */

function WaveLines() {
  return (
    <svg
      viewBox="0 0 800 500"
      fill="none"
      preserveAspectRatio="none"
      aria-hidden="true"
      className="pointer-events-none absolute right-0 top-[14%] hidden h-[62%] w-[68%] md:block"
    >
      <g strokeWidth="1">
        <path
          d="M0 420C150 400 220 250 380 220S640 260 800 120"
          stroke="rgba(139,92,246,0.22)"
        />
        <path
          d="M0 440C160 430 240 290 400 250S650 300 800 160"
          stroke="rgba(99,102,241,0.2)"
        />
        <path
          d="M0 460C170 455 260 330 420 285S660 340 800 205"
          stroke="rgba(139,92,246,0.18)"
        />
        <path
          d="M0 480C180 480 280 370 440 320S670 380 800 250"
          stroke="rgba(59,130,246,0.16)"
        />
        <path
          d="M40 500C200 500 300 410 460 355S690 420 800 300"
          stroke="rgba(139,92,246,0.14)"
        />
      </g>
    </svg>
  );
}

/* ------------------------------------------------------------------ */
/* Capabilities                                                        */
/* ------------------------------------------------------------------ */

const capabilities = [
  {
    label: "Automatic\nAnalysis",
    tone: "blue" as const,
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="h-6 w-6"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M12 2.5 20 7v10l-8 4.5L4 17V7l8-4.5Z" />
        <circle cx="12" cy="12" r="3" />
        <path d="M12 9V6.5M14.6 13.5l2.1 1.2M9.4 13.5l-2.1 1.2" />
      </svg>
    ),
  },
  {
    label: "Smart\nExperimentation",
    tone: "blue" as const,
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="h-6 w-6"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <circle cx="12" cy="6" r="2.6" />
        <circle cx="5.5" cy="17.5" r="2.6" />
        <circle cx="18.5" cy="17.5" r="2.6" />
        <path d="M10.7 8.3 7 15.2M13.3 8.3 17 15.2M8.1 17.5h7.8" />
      </svg>
    ),
  },
  {
    label: "Evolutionary\nOptimization",
    tone: "violet" as const,
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="h-6 w-6"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M8 3c0 5 8 5 8 9s-8 4-8 9" />
        <path d="M16 3c0 5-8 5-8 9s8 4 8 9" />
        <path d="M9.2 6.5h5.6M8.6 12h6.8M9.2 17.5h5.6" />
      </svg>
    ),
  },
  {
    label: "Best\nModel",
    tone: "violet" as const,
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="h-6 w-6"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M8 4h8v4a4 4 0 0 1-8 0V4Z" />
        <path d="M9 20h6M12 12v8M8 6H4v1a5 5 0 0 0 5 5M16 6h4v1a5 5 0 0 1-5 5" />
      </svg>
    ),
  },
];

const toneClasses = {
  blue: "border-blue-400/25 text-blue-400 shadow-[0_0_26px_rgba(59,130,246,0.28)]",
  violet:
    "border-violet-400/25 text-violet-400 shadow-[0_0_26px_rgba(139,92,246,0.3)]",
};

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export default async function Home() {
  const user = await getSession();
  return (
    <main
      className="relative flex min-h-screen flex-col overflow-hidden bg-[#05070f]"
      style={{
        backgroundImage:
          "radial-gradient(ellipse 60% 55% at 78% 62%, rgba(91,50,200,0.30), transparent 70%), radial-gradient(ellipse 50% 40% at 8% 0%, rgba(40,50,140,0.22), transparent 70%)",
      }}
    >
      <WaveLines />

      {/* Header */}
      <header className="relative z-20">
        <div className="mx-auto flex h-20 w-full max-w-[1240px] items-center px-6 lg:px-8">
          <Link href="/" className="flex items-center gap-3">
            <LogoMark />
            <span className="text-2xl font-bold tracking-tight text-white">
              EvoMind
            </span>
          </Link>

          <nav aria-label="Main navigation" className="ml-auto flex items-center gap-4 text-sm text-slate-200 sm:gap-8">
            {user ? <>
              <Link href="/projects" className="hover:text-white">Projects</Link>
              <Link href="/research/llm-guidance-study" className="hidden hover:text-white sm:block">Research</Link>
              <Link href="/account" aria-label="Account" className="flex h-10 w-10 items-center justify-center rounded-full border border-sky-300/20 bg-sky-900/50 font-semibold text-sky-100">{user.email.slice(0, 1).toUpperCase()}</Link>
            </> : <>
              <Link href="/login" className="hover:text-white">Sign In</Link>
              <Link href="/register" className="ev-primary-button px-4 py-2.5">Start for Free</Link>
            </>}
          </nav>
        </div>
      </header>

      {/* Hero + capabilities */}
      <section className="relative z-10 mx-auto flex w-full max-w-[1240px] flex-1 flex-col px-6 pb-10 lg:px-8">
        <div className="grid flex-1 items-center gap-8 py-10 md:grid-cols-[1.05fr_0.95fr]">
          <div>
            <h1 className="text-5xl font-bold leading-none tracking-tight text-white sm:text-6xl lg:text-7xl">
              EvoMind
            </h1>

            <p className="mt-4 text-2xl font-medium leading-snug tracking-tight text-slate-200 lg:text-[28px]">
              AI-Powered Automation <br className="hidden sm:block" />
              for Machine Learning Pipeline Optimization
            </p>

            <p className="mt-7 max-w-[560px] text-base leading-7 text-slate-200 lg:text-lg lg:leading-8">
              Upload your data, describe your problem, and let EvoMind{" "}
              <br className="hidden lg:block" />
              automatically discover, experiment, and find the best model.
            </p>

            <div className="mt-9">
              <Link
                href={user ? "/projects/new" : "/register"}
                className="inline-flex h-14 w-full max-w-[340px] items-center justify-center gap-2 rounded-xl border border-white/20 bg-linear-to-r from-violet-500 to-blue-500 text-base font-semibold text-white shadow-[0_0_40px_rgba(124,92,255,0.45)] transition hover:brightness-110"
              >
                {user ? "Create Project" : "Start for Free"}
              </Link>
              <Link href={user ? "/projects" : "/login"} className="mt-4 block w-fit text-sm font-medium text-slate-200 hover:text-white">{user ? "View Projects" : "Sign In"} →</Link>
            </div>
          </div>

          <div className="hidden md:flex md:items-center md:justify-center">
            <IntelligenceVisual />
          </div>
        </div>

        {/* Capabilities row */}
        <div className="grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-4">
          {capabilities.map((item) => (
            <div
              key={item.label}
              className="flex flex-col items-center text-center"
            >
              <div
                className={`flex h-14 w-14 items-center justify-center rounded-2xl border bg-white/3 ${toneClasses[item.tone]}`}
              >
                {item.icon}
              </div>

              <p className="mt-3 whitespace-pre-line text-sm font-medium leading-5 text-white">
                {item.label}
              </p>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}
