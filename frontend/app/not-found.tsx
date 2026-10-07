import Link from "@/components/app-link";
export default function NotFound() {
  return <main className="flex min-h-screen items-center justify-center bg-[#070b16] p-6 text-white"><section className="ev-panel max-w-md p-8"><p className="text-sm text-violet-300">EvoMind · 404</p><h1 className="mt-3 text-2xl font-semibold">Page not found</h1><p className="mt-3 text-sm leading-6 text-slate-400">This page is unavailable or you do not have access.</p><Link href="/projects" className="ev-primary-button mt-6 px-5 py-3">View Projects</Link></section></main>;
}
