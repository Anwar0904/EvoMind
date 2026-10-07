"use client";
export default function ErrorPage({ reset }: { reset: () => void }) {
  return <main className="flex min-h-screen items-center justify-center bg-[#070b16] p-6 text-white"><section className="ev-panel max-w-md p-8"><p className="text-sm text-violet-300">EvoMind</p><h1 className="mt-3 text-2xl font-semibold">Unable to load this page</h1><p className="mt-3 text-sm leading-6 text-slate-400">Please try again in a moment.</p><button type="button" onClick={reset} className="ev-primary-button mt-6 px-5 py-3">Try Again</button></section></main>;
}
