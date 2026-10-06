"use client";

import Link from "next/link";
import {
  ChangeEvent,
  DragEvent,
  FormEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { useParams, useRouter } from "next/navigation";

import PrimaryButton from "@/components/primary-button";
import StatusBadge from "@/components/status-badge";
import WorkflowHeader from "@/components/workflow-header";
import { API_BASE_URL, Dataset } from "@/lib/api";

function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function DatasetsPage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();

  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);

  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadDatasets = useCallback(async () => {
    try {
      const response = await fetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}/datasets`,
        {
          credentials: "include",
        },
      );

      if (response.status === 401) {
        router.replace("/login");
        return;
      }

      if (response.status === 404) {
        setError("Project not found.");
        return;
      }

      if (!response.ok) {
        setError("Unable to load datasets.");
        return;
      }

      const data: Dataset[] = await response.json();

      setDatasets(data);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setLoading(false);
    }
  }, [params.id, router]);

  useEffect(() => {
    // Initial synchronization with the persisted backend dataset state.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadDatasets();
  }, [loadDatasets]);

  function selectFile(selected: File | null) {
    if (!selected) {
      return;
    }

    const lowerName = selected.name.toLowerCase();

    if (!lowerName.endsWith(".csv")) {
      setError("EvoMind currently accepts CSV datasets only.");
      return;
    }

    setFile(selected);
    setError(null);

    if (!name.trim()) {
      setName(selected.name.replace(/\.csv$/i, ""));
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    selectFile(event.target.files?.[0] ?? null);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();

    setDragging(false);

    selectFile(event.dataTransfer.files?.[0] ?? null);
  }

  async function handleUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const trimmedName = name.trim();

    if (!file) {
      setError("Choose a CSV file.");
      return;
    }

    if (!trimmedName) {
      setError("Enter a dataset name.");
      return;
    }

    setUploading(true);
    setError(null);

    const formData = new FormData();

    formData.append("name", trimmedName);

    formData.append("file", file);

    try {
      const response = await fetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}/datasets`,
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

      if (response.status === 404) {
        setError("Project not found.");
        return;
      }

      if (!response.ok) {
        const data = await response.json();

        setError(
          typeof data.detail === "string"
            ? data.detail
            : "Dataset upload failed.",
        );

        return;
      }

      const created: Dataset = await response.json();

      setName("");
      setFile(null);

      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }

      router.push(`/projects/${params.id}/datasets/${created.id}`);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      <WorkflowHeader currentStep={2} backHref={`/projects/${params.id}`} />

      <section className="mx-auto w-full max-w-5xl px-6 py-10 sm:py-12">
        <div>
          <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
            Dataset
          </p>

          <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
            Upload Your Dataset
          </h1>

          <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
            Upload the CSV dataset that EvoMind will use for analysis and
            controlled machine-learning experimentation.
          </p>
        </div>

        <form onSubmit={handleUpload} className="mt-8">
          <div
            onDragEnter={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={(event) => {
              event.preventDefault();
              setDragging(false);
            }}
            onDrop={handleDrop}
            className={`
              relative
              flex
              min-h-[260px]
              flex-col
              items-center
              justify-center
              overflow-hidden
              rounded-xl
              border
              border-dashed
              px-6
              py-10
              text-center
              transition
              ${
                dragging
                  ? "border-violet-400 bg-violet-500/[0.08]"
                  : "border-violet-400/45 bg-[#0b1120]"
              }
            `}
          >
            <div
              className="
                pointer-events-none
                absolute
                left-1/2
                top-1/2
                h-52
                w-52
                -translate-x-1/2
                -translate-y-1/2
                rounded-full
                bg-violet-600/10
                blur-[80px]
              "
            />

            <div className="relative">
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-xl border border-violet-400/25 bg-violet-500/10 text-violet-300">
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  className="h-7 w-7"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  aria-hidden="true"
                >
                  <path d="M12 16V4" />
                  <path d="m7 9 5-5 5 5" />
                  <path d="M5 14a4 4 0 0 0 0 8h14a4 4 0 0 0 0-8" />
                </svg>
              </div>

              <h2 className="mt-5 text-base font-medium text-white">
                Drag & drop CSV file here
              </h2>

              <p className="mt-1 text-xs text-slate-600">or</p>

              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="ev-primary-button mt-4 min-w-[175px] px-5 py-2.5 text-sm font-medium"
              >
                Browse Files
              </button>

              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                onChange={handleFileChange}
                className="hidden"
              />

              <p className="mt-4 text-[11px] text-slate-600">CSV format</p>
            </div>
          </div>

          {file && (
            <div className="ev-panel mt-4 flex flex-col gap-4 p-4 sm:flex-row sm:items-center">
              <div className="flex min-w-0 flex-1 items-center gap-4">
                <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border border-blue-400/20 bg-blue-500/10 text-blue-300">
                  <svg
                    viewBox="0 0 24 24"
                    fill="none"
                    className="h-5 w-5"
                    stroke="currentColor"
                    strokeWidth="1.7"
                  >
                    <path d="M7 3h7l4 4v14H7z" />
                    <path d="M14 3v5h5" />
                    <path d="M9.5 13h5M9.5 16h5" />
                  </svg>
                </div>

                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-white">
                    {file.name}
                  </p>

                  <p className="mt-1 text-xs text-slate-500">
                    {formatBytes(file.size)}
                  </p>
                </div>
              </div>

              <div className="flex h-7 w-7 items-center justify-center rounded-full bg-emerald-400/10 text-emerald-300">
                ✓
              </div>
            </div>
          )}

          {file && (
            <div className="ev-panel mt-4 p-5">
              <label
                htmlFor="dataset-name"
                className="text-sm font-medium text-slate-200"
              >
                Dataset Name
              </label>

              <p className="mt-1 text-xs text-slate-600">
                A readable name for this dataset inside the project.
              </p>

              <input
                id="dataset-name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                required
                maxLength={255}
                className="ev-input mt-3 px-4 py-3"
                placeholder="Customer Churn"
              />
            </div>
          )}

          {error && (
            <div className="mt-4 rounded-lg border border-rose-400/20 bg-rose-400/[0.06] px-4 py-3 text-sm text-rose-300">
              {error}
            </div>
          )}

          <div className="mt-6 flex justify-end">
            <PrimaryButton
              type="submit"
              disabled={uploading || !file || !name.trim()}
              className="min-w-[165px]"
            >
              {uploading ? "Uploading..." : "Upload & Continue →"}
            </PrimaryButton>
          </div>
        </form>

        <section className="mt-14">
          <div className="flex items-center justify-between border-b border-white/[0.06] pb-4">
            <div>
              <h2 className="text-sm font-medium text-slate-300">
                Existing datasets
              </h2>

              <p className="mt-1 text-xs text-slate-600">
                Previously uploaded datasets remain available as project
                resources.
              </p>
            </div>

            {!loading && (
              <span className="text-xs text-slate-600">{datasets.length}</span>
            )}
          </div>

          {loading && (
            <div className="mt-4 text-sm text-slate-600">
              Loading datasets...
            </div>
          )}

          {!loading && datasets.length === 0 && (
            <div className="mt-4 rounded-xl border border-dashed border-white/[0.07] px-6 py-8 text-center text-sm text-slate-600">
              No datasets have been uploaded for this project yet.
            </div>
          )}

          <div className="mt-4 space-y-3">
            {datasets.map((dataset) => (
              <Link
                key={dataset.id}
                href={`/projects/${params.id}/datasets/${dataset.id}`}
                className="ev-panel group flex flex-col gap-4 p-4 transition hover:border-violet-400/25 sm:flex-row sm:items-center"
              >
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-blue-400/15 bg-blue-500/8 text-blue-300">
                  <svg
                    viewBox="0 0 24 24"
                    fill="none"
                    className="h-5 w-5"
                    stroke="currentColor"
                    strokeWidth="1.7"
                  >
                    <ellipse cx="12" cy="5" rx="7" ry="3" />

                    <path d="M5 5v7c0 1.7 3.1 3 7 3s7-1.3 7-3V5" />
                    <path d="M5 12v7c0 1.7 3.1 3 7 3s7-1.3 7-3v-7" />
                  </svg>
                </div>

                <div className="min-w-0 flex-1">
                  <h3 className="text-sm font-medium text-white">
                    {dataset.name}
                  </h3>

                  {dataset.latest_version && (
                    <p className="mt-1 truncate text-xs text-slate-500">
                      {dataset.latest_version.original_filename}
                      {" · "}
                      {dataset.latest_version.row_count} rows
                      {" · "}
                      {dataset.latest_version.column_count} columns
                    </p>
                  )}
                </div>

                <div className="flex items-center gap-4">
                  {dataset.latest_version && (
                    <StatusBadge status={dataset.latest_version.status} />
                  )}

                  <span className="text-xs text-slate-600">
                    {dataset.version_count}{" "}
                    {dataset.version_count === 1 ? "version" : "versions"}
                  </span>

                  <span className="text-violet-300 transition group-hover:translate-x-1">
                    →
                  </span>
                </div>
              </Link>
            ))}
          </div>
        </section>
      </section>
    </main>
  );
}
