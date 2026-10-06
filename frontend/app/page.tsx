import Link from "next/link";

function LogoMark() {
  return (
    <div
      className="
        relative
        flex
        h-9
        w-9
        items-center
        justify-center
        rounded-xl
        border
        border-violet-400/35
        bg-violet-500/10
        shadow-[0_0_30px_rgba(124,58,237,0.2)]
      "
    >
      <svg
        viewBox="0 0 32 32"
        fill="none"
        className="h-6 w-6"
        aria-hidden="true"
      >
        <path
          d="M16 4 8 8.5v9L16 22l8-4.5v-9L16 4Z"
          stroke="url(#brainGradient)"
          strokeWidth="1.6"
        />

        <path
          d="M16 4v18M8 8.5l8 4.5 8-4.5M8 17.5l8-4.5 8 4.5"
          stroke="url(#brainGradient)"
          strokeWidth="1.2"
          opacity=".8"
        />

        <defs>
          <linearGradient
            id="brainGradient"
            x1="7"
            y1="6"
            x2="25"
            y2="23"
            gradientUnits="userSpaceOnUse"
          >
            <stop stopColor="#9B5CFF" />
            <stop offset="1" stopColor="#2D9BFF" />
          </linearGradient>
        </defs>
      </svg>
    </div>
  );
}

function IntelligenceVisual() {
  const layers = [
    {
      top: "10%",
      width: "58%",
      opacity: "opacity-80",
    },
    {
      top: "27%",
      width: "69%",
      opacity: "opacity-85",
    },
    {
      top: "44%",
      width: "79%",
      opacity: "opacity-90",
    },
    {
      top: "61%",
      width: "90%",
      opacity: "opacity-100",
    },
  ];

  return (
    <div
      className="
        relative
        mx-auto
        aspect-square
        w-full
        max-w-107.5
      "
    >
      <div
        className="
          absolute
          left-1/2
          top-1/2
          h-[65%]
          w-[65%]
          -translate-x-1/2
          -translate-y-1/2
          rounded-full
          bg-violet-600/20
          blur-[70px]
        "
      />

      <div
        className="
          absolute
          left-[62%]
          top-[43%]
          h-[45%]
          w-[45%]
          -translate-x-1/2
          -translate-y-1/2
          rounded-full
          bg-blue-500/10
          blur-[60px]
        "
      />

      <div className="absolute inset-[11%]">
        {layers.map((layer, index) => (
          <div
            key={index}
            className={`
                absolute
                left-1/2
                ${layer.opacity}
              `}
            style={{
              top: layer.top,
              width: layer.width,
              transform: "translateX(-50%) rotateX(59deg) rotateZ(45deg)",
            }}
          >
            <div
              className="
                  aspect-square
                  rounded-[18px]
                  border
                  border-blue-300/35
                  bg-linear-to-br
                  from-blue-500/75
                  via-indigo-500/70
                  to-violet-600/80
                  shadow-[0_0_34px_rgba(82,70,255,0.25)]
                "
            >
              <div
                className="
                    absolute
                    inset-[8%]
                    rounded-[13px]
                    border
                    border-white/15
                  "
              />
            </div>
          </div>
        ))}
      </div>

      <div
        className="
          absolute
          bottom-[12%]
          left-1/2
          h-[12%]
          w-[72%]
          -translate-x-1/2
          rounded-full
          bg-violet-500/20
          blur-2xl
        "
      />
    </div>
  );
}

const capabilities = [
  {
    title: "Automatic Analysis",
    description: "Understand datasets and data quality.",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="h-5 w-5"
        stroke="currentColor"
        strokeWidth="1.7"
      >
        <path d="M4 19V9m5 10V5m6 14v-7m5 7V3" />
      </svg>
    ),
  },
  {
    title: "Smart Experimentation",
    description: "Run reproducible ML experiments.",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="h-5 w-5"
        stroke="currentColor"
        strokeWidth="1.7"
      >
        <circle cx="12" cy="7" r="3" />
        <circle cx="6" cy="17" r="3" />
        <circle cx="18" cy="17" r="3" />
        <path d="M10 9.5 7.5 14M14 9.5l2.5 4.5M9 17h6" />
      </svg>
    ),
  },
  {
    title: "Evolutionary Optimization",
    description: "Improve pipelines generation by generation.",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="h-5 w-5"
        stroke="currentColor"
        strokeWidth="1.7"
      >
        <path d="M5 6c4 0 5 4 7 6s3 6 7 6" />
        <path d="M5 18c4 0 5-4 7-6s3-6 7-6" />
        <path d="m16 4 3 2-3 2M16 16l3 2-3 2" />
      </svg>
    ),
  },
  {
    title: "Best Model",
    description: "Identify and validate the strongest pipeline.",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="h-5 w-5"
        stroke="currentColor"
        strokeWidth="1.7"
      >
        <path d="M8 4h8v4a4 4 0 0 1-8 0V4Z" />
        <path d="M9 20h6M12 12v8M8 6H4v1a5 5 0 0 0 5 5M16 6h4v1a5 5 0 0 1-5 5" />
      </svg>
    ),
  },
];

export default function Home() {
  return (
    <main
      className="
        ev-grid-background
        relative
        min-h-screen
        overflow-hidden
        bg-[#070b16]
      "
    >
      <div
        className="
          pointer-events-none
          absolute
          -left-52
          top-24
          h-105
          w-105
          rounded-full
          bg-indigo-900/10
          blur-[100px]
        "
      />

      <div
        className="
          pointer-events-none
          absolute
          right-0
          top-0
          h-[540px]
          w-[540px]
          rounded-full
          bg-violet-700/8
          blur-[120px]
        "
      />

      <header
        className="
          relative
          z-20
          border-b
          border-white/4.5
        "
      >
        <div
          className="
            mx-auto
            flex
            h-18
            w-full
            max-w-310
            items-center
            justify-between
            px-6
            lg:px-8
          "
        >
          <Link href="/" className="flex items-center gap-3">
            <LogoMark />

            <span className="text-base font-semibold tracking-tight text-white">
              EvoMind
            </span>
          </Link>

          <nav
            className="
              hidden
              items-center
              gap-8
              text-xs
              text-slate-500
              md:flex
            "
          >
            <Link href="/" className="text-slate-200">
              Dashboard
            </Link>

            <Link href="/projects" className="transition hover:text-white">
              Projects
            </Link>

            <Link href="/research/llm-guidance-study" className="transition hover:text-white">
              Research Study
            </Link>

            <span
              className="cursor-default text-slate-700"
              title="Available in a later milestone"
            >
              Models
            </span>

            <span
              className="cursor-default text-slate-700"
              title="Documentation interface planned later"
            >
              Docs
            </span>
          </nav>

          <Link href="/research/llm-guidance-study" className="text-xs text-violet-300 md:hidden">Research Study</Link>

          <Link
            href="/account"
            className="
              flex
              h-8
              w-8
              items-center
              justify-center
              rounded-full
              border
              border-blue-300/15
              bg-blue-400/10
              text-[10px]
              font-semibold
              text-blue-200
            "
          >
            A
          </Link>
        </div>
      </header>

      <section
        className="
          relative
          z-10
          mx-auto
          grid
          min-h-[calc(100vh-72px)]
          w-full
          max-w-[1240px]
          grid-cols-1
          items-center
          gap-6
          px-6
          pb-8
          pt-12
          lg:grid-cols-[0.98fr_1.02fr]
          lg:px-8
          lg:pb-0
          lg:pt-0
        "
      >
        <div className="max-w-[570px]">
          <div
            className="
              inline-flex
              items-center
              gap-2
              rounded-full
              border
              border-violet-400/15
              bg-violet-500/[0.045]
              px-3
              py-1.5
              text-[10px]
              font-medium
              uppercase
              tracking-[0.16em]
              text-violet-300
            "
          >
            <span
              className="
                h-1.5
                w-1.5
                rounded-full
                bg-violet-400
                shadow-[0_0_10px_rgba(167,139,250,0.8)]
              "
            />
            LLM-guided evolutionary AutoML
          </div>

          <h1
            className="
              mt-6
              max-w-[500px]
              text-[46px]
              font-semibold
              leading-[0.98]
              tracking-[-0.045em]
              text-white
              sm:text-[58px]
              lg:text-[66px]
            "
          >
            EvoMind
          </h1>

          <p
            className="
              mt-3
              max-w-[510px]
              text-xl
              font-medium
              leading-snug
              tracking-tight
              text-slate-200
              sm:text-2xl
            "
          >
            AI-Powered Automation for Machine Learning Pipeline Optimization
          </p>

          <p
            className="
              mt-5
              max-w-[520px]
              text-sm
              leading-6
              text-slate-500
            "
          >
            Upload your data, define your machine-learning problem, and let
            EvoMind evaluate, evolve, and compare validated pipelines under
            controlled computational budgets.
          </p>

          <div className="mt-8">
            <Link
              href="/projects/new"
              className="
                ev-primary-button
                min-w-[240px]
                px-7
                py-3
                text-sm
                font-semibold
              "
            >
              <span className="text-lg leading-none">+</span>
              Create New Project
            </Link>
          </div>
        </div>

        <div
          className="
            hidden
            lg:flex
            lg:items-center
            lg:justify-center
          "
        >
          <IntelligenceVisual />
        </div>

        <div
          className="
            grid
            grid-cols-2
            gap-px
            overflow-hidden
            rounded-xl
            border
            border-white/[0.055]
            bg-white/[0.055]
            lg:col-span-2
            lg:grid-cols-4
          "
        >
          {capabilities.map((capability) => (
            <div
              key={capability.title}
              className="
                  bg-[#080d19]/95
                  px-5
                  py-5
                  transition
                  hover:bg-[#0c1221]
                "
            >
              <div
                className="
                    flex
                    h-9
                    w-9
                    items-center
                    justify-center
                    rounded-lg
                    border
                    border-violet-400/15
                    bg-violet-500/[0.07]
                    text-violet-300
                  "
              >
                {capability.icon}
              </div>

              <h2
                className="
                    mt-4
                    text-sm
                    font-medium
                    text-white
                  "
              >
                {capability.title}
              </h2>

              <p
                className="
                    mt-1.5
                    max-w-[220px]
                    text-xs
                    leading-5
                    text-slate-600
                  "
              >
                {capability.description}
              </p>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}
