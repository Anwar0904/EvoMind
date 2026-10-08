import type { ReactNode } from "react";

export default function ErrorState({ children }: { children: ReactNode }) {
  return <p role="alert" className="rounded-xl border border-rose-400/20 p-5 text-sm text-rose-300">{children}</p>;
}
