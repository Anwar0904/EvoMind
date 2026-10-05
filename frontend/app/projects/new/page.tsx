"use client";

import Link from "next/link";
import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";

import PrimaryButton from "@/components/primary-button";
import WorkflowHeader from "@/components/workflow-header";
import { API_BASE_URL } from "@/lib/api";

export default function NewProjectPage() {
  const router = useRouter();

  const [name, setName] = useState("");
  const [description, setDescription] = useState("");

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/projects`, {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name,
          description: description.trim() || null,
        }),
      });

      if (response.status === 401) {
        router.replace("/login");
        return;
      }

      if (!response.ok) {
        const data = await response.json();

        setError(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to create project.",
        );

        return;
      }

      const project = await response.json();

      router.push(`/projects/${project.id}/datasets`);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      <WorkflowHeader currentStep={1} backHref="/projects" />

      <section className="mx-auto w-full max-w-4xl px-6 py-10 sm:py-12">
        <div>
          <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
            Project setup
          </p>

          <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
            Create New Project
          </h1>

          <p className="mt-2 text-sm text-slate-500">
            Tell EvoMind about the research problem you want to investigate.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="ev-panel mt-8 p-6 sm:p-8">
          <div>
            <label
              htmlFor="name"
              className="text-sm font-medium text-slate-200"
            >
              Project Name
            </label>

            <input
              id="name"
              value={name}
              onChange={(event) => setName(event.target.value)}
              required
              maxLength={200}
              placeholder="Customer Churn Optimization"
              className="ev-input mt-2 px-4 py-3"
            />
          </div>

          <div className="mt-6">
            <label
              htmlFor="description"
              className="text-sm font-medium text-slate-200"
            >
              Problem Description
            </label>

            <textarea
              id="description"
              value={description}
              onChange={(event) => setDescription(event.target.value)}
              maxLength={2000}
              rows={5}
              placeholder="Describe the machine-learning problem you want EvoMind to optimize."
              className="ev-input mt-2 resize-none px-4 py-3 leading-6"
            />
          </div>

          <div className="mt-6 grid gap-4 sm:grid-cols-2">
            <div>
              <label className="text-sm font-medium text-slate-200">
                Task Type
              </label>

              <div className="mt-2 rounded-lg border border-white/[0.07] bg-[#0c1220] px-4 py-3">
                <div className="text-sm text-slate-300">
                  Determined later from validated ML configuration
                </div>

                <div className="mt-1 text-[11px] text-slate-600">
                  EvoMind will not guess task configuration at project creation.
                </div>
              </div>
            </div>

            <div>
              <label className="text-sm font-medium text-slate-200">
                Target Metric
              </label>

              <div className="mt-2 rounded-lg border border-white/[0.07] bg-[#0c1220] px-4 py-3">
                <div className="text-sm text-slate-300">
                  Configured with experiment plan
                </div>

                <div className="mt-1 text-[11px] text-slate-600">
                  Metrics remain explicit and reproducible.
                </div>
              </div>
            </div>
          </div>

          <div className="mt-6">
            <label className="text-sm font-medium text-slate-200">
              Project Visibility
            </label>

            <div className="mt-2 rounded-lg border border-white/[0.07] bg-[#0c1220] px-4 py-3 text-sm text-slate-300">
              Private
            </div>
          </div>

          {error && (
            <div className="mt-6 rounded-lg border border-rose-400/20 bg-rose-400/[0.06] px-4 py-3 text-sm text-rose-300">
              {error}
            </div>
          )}

          <div className="mt-8 flex flex-wrap items-center justify-end gap-3 border-t border-white/[0.06] pt-6">
            <Link
              href="/projects"
              className="ev-secondary-button min-h-11 px-5 py-2.5 text-sm"
            >
              Cancel
            </Link>

            <PrimaryButton
              type="submit"
              disabled={loading}
              className="min-w-[150px]"
            >
              {loading ? "Creating..." : "Next →"}
            </PrimaryButton>
          </div>
        </form>
      </section>
    </main>
  );
}
