"use client";

import { apiFetch } from "@/lib/http";

import Link from "@/components/app-link";
import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import MetricCard from "@/components/metric-card";
import PrimaryButton from "@/components/primary-button";
import StatusBadge from "@/components/status-badge";
import WorkflowHeader from "@/components/workflow-header";
import { API_BASE_URL, DatasetDetail } from "@/lib/api";

function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function DatasetDetailPage() {
  const params = useParams<{
    id: string;
    datasetId: string;
  }>();

  const router = useRouter();

  const [dataset, setDataset] = useState<DatasetDetail | null>(null);

  const [file, setFile] = useState<File | null>(null);

  const [loading, setLoading] = useState(true);

  const [uploading, setUploading] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadDataset = useCallback(async () => {
    try {
      const response = await apiFetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}/datasets/${params.datasetId}`,
        {
          credentials: "include",
        },
      );

      if (response.status === 401) {
        router.replace("/login");
        return;
      }

      if (response.status === 404) {
        setError("Dataset not found.");
        return;
      }

      if (!response.ok) {
        setError("Unable to load dataset.");
        return;
      }

      const data: DatasetDetail = await response.json();

      setDataset(data);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setLoading(false);
    }
  }, [params.id, params.datasetId, router]);

  useEffect(() => {
    // Initial synchronization with the persisted backend dataset state.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadDataset();
  }, [loadDataset]);

  async function handleVersionUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!file) {
      setError("Choose a CSV file.");
      return;
    }

    setUploading(true);
    setError(null);

    const formData = new FormData();

    formData.append("file", file);

    try {
      const response = await apiFetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}/datasets/${params.datasetId}/versions`,
        {
          method: "POST",
          credentials: "include",
          body: formData,
        },
      );

      if (response.status === 401) {
        router.replace("/login");
        return;
      }

      if (!response.ok) {
        const data = await response.json();

        setError(
          typeof data.detail === "string"
            ? data.detail
            : "Version upload failed.",
        );

        return;
      }

      setFile(null);

      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }

      await loadDataset();
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setUploading(false);
    }
  }

  if (loading) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={2}
          backHref={`/projects/${params.id}/datasets`}
        />

        <div className="mx-auto max-w-5xl px-6 py-12 text-sm text-slate-500">
          Loading dataset...
        </div>
      </main>
    );
  }

  if (!dataset) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={2}
          backHref={`/projects/${params.id}/datasets`}
        />

        <div className="mx-auto max-w-5xl px-6 py-12">
          <div className="rounded-xl border border-rose-400/20 bg-rose-400/[0.06] p-5 text-sm text-rose-300">
            {error ?? "Dataset not found."}
          </div>
        </div>
      </main>
    );
  }

  const latest = dataset.latest_version;

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      <WorkflowHeader
        currentStep={2}
        backHref={`/projects/${params.id}/datasets`}
      />

      <section className="mx-auto w-full max-w-5xl px-6 py-10 sm:py-12">
        <div className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
              Dataset workspace
            </p>

            <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
              {dataset.name}
            </h1>

            <p className="mt-2 text-sm text-slate-500">
              {dataset.version_count}{" "}
              {dataset.version_count === 1
                ? "immutable version"
                : "immutable versions"}
            </p>
          </div>

          {latest && <StatusBadge status={latest.status} />}
        </div>

        {error && (
          <div className="mt-6 rounded-lg border border-rose-400/20 bg-rose-400/[0.06] px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}

        {latest && (
          <>
            <div className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <MetricCard
                value={latest.row_count.toLocaleString()}
                label="Rows"
              />

              <MetricCard value={latest.column_count} label="Columns" />

              <MetricCard
                value={`v${latest.version_number}`}
                label="Current Version"
              />

              <MetricCard
                value={formatBytes(latest.size_bytes)}
                label="File Size"
              />
            </div>

            <div className="ev-panel mt-5 p-5 sm:p-6">
              <div className="flex flex-col gap-5 sm:flex-row sm:items-center">
                <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg border border-blue-400/20 bg-blue-500/10 text-blue-300">
                  <svg
                    viewBox="0 0 24 24"
                    fill="none"
                    className="h-6 w-6"
                    stroke="currentColor"
                    strokeWidth="1.7"
                  >
                    <path d="M7 3h7l4 4v14H7z" />
                    <path d="M14 3v5h5" />
                    <path d="M9.5 13h5M9.5 16h5" />
                  </svg>
                </div>

                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium text-white">
                    {latest.original_filename}
                  </p>

                  <p className="mt-1 text-xs text-slate-500">
                    Dataset version {latest.version_number}
                    {" · "}
                    {new Date(latest.created_at).toLocaleString()}
                  </p>
                </div>

                <div className="flex flex-wrap gap-3">
                  <Link
                    href={`/projects/${params.id}/datasets`}
                    className="ev-secondary-button min-h-11 px-4 py-2.5 text-sm"
                  >
                    Datasets
                  </Link>

                  <PrimaryButton
                    href={`/projects/${params.id}/datasets/${params.datasetId}/analysis`}
                  >
                    Analyze Dataset →
                  </PrimaryButton>
                </div>
              </div>
            </div>
          </>
        )}

        <div className="mt-10 grid gap-6 lg:grid-cols-[0.78fr_1.22fr]">
          <section className="ev-panel p-5 sm:p-6">
            <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
              Versioning
            </p>

            <h2 className="mt-2 text-lg font-semibold">Upload New Version</h2>

            <p className="mt-2 text-sm leading-6 text-slate-500">
              Existing versions remain unchanged. New files become immutable
              dataset versions for reproducible experiments.
            </p>

            <form onSubmit={handleVersionUpload} className="mt-6">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex min-h-[120px] w-full flex-col items-center justify-center rounded-xl border border-dashed border-violet-400/30 bg-violet-500/[0.025] p-5 text-center transition hover:border-violet-400/55 hover:bg-violet-500/[0.05]"
              >
                <span className="text-sm font-medium text-slate-300">
                  {file ? file.name : "Choose another CSV version"}
                </span>

                <span className="mt-1 text-xs text-slate-600">
                  {file ? formatBytes(file.size) : "Browse files"}
                </span>
              </button>

              <input
                ref={fileInputRef}
                id="dataset-version-file"
                type="file"
                accept=".csv,text/csv"
                onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                className="hidden"
              />

              <PrimaryButton
                type="submit"
                disabled={uploading || !file}
                className="mt-4 w-full"
              >
                {uploading ? "Uploading..." : "Upload New Version"}
              </PrimaryButton>
            </form>
          </section>

          <section className="ev-panel overflow-hidden">
            <div className="border-b border-white/[0.06] px-5 py-5 sm:px-6">
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                Provenance
              </p>

              <h2 className="mt-2 text-lg font-semibold">Version History</h2>

              <p className="mt-1 text-sm text-slate-500">
                Every experiment can reference the exact dataset version used.
              </p>
            </div>

            <div className="divide-y divide-white/[0.055]">
              {dataset.versions.map((version) => (
                <div key={version.id} className="p-5 sm:p-6">
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                    <div>
                      <div className="flex items-center gap-3">
                        <h3 className="text-sm font-medium text-white">
                          Version {version.version_number}
                        </h3>

                        <StatusBadge status={version.status} />
                      </div>

                      <p className="mt-2 text-xs text-slate-500">
                        {version.original_filename}
                      </p>
                    </div>

                    <span className="text-[11px] text-slate-600">
                      {new Date(version.created_at).toLocaleString()}
                    </span>
                  </div>

                  <div className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
                    <div className="rounded-lg border border-white/[0.055] bg-white/[0.02] p-3">
                      <p className="text-slate-600">Rows</p>

                      <p className="mt-1 font-medium text-slate-300">
                        {version.row_count.toLocaleString()}
                      </p>
                    </div>

                    <div className="rounded-lg border border-white/[0.055] bg-white/[0.02] p-3">
                      <p className="text-slate-600">Columns</p>

                      <p className="mt-1 font-medium text-slate-300">
                        {version.column_count}
                      </p>
                    </div>

                    <div className="rounded-lg border border-white/[0.055] bg-white/[0.02] p-3">
                      <p className="text-slate-600">Size</p>

                      <p className="mt-1 font-medium text-slate-300">
                        {formatBytes(version.size_bytes)}
                      </p>
                    </div>
                  </div>

                  <div className="mt-4">
                    <p className="text-[10px] uppercase tracking-[0.12em] text-slate-700">
                      SHA-256
                    </p>

                    <p className="mt-1 break-all font-mono text-[10px] leading-5 text-slate-600">
                      {version.sha256}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      </section>
    </main>
  );
}
