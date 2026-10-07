"use client";

import { apiFetch } from "@/lib/http";

import Link from "@/components/app-link";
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

import StatusBadge from "@/components/status-badge";
import WorkflowHeader from "@/components/workflow-header";
import { API_BASE_URL, Dataset } from "@/lib/api";
import {
  fieldClass,
  getErrorMessage,
  pageBackgroundStyle,
  panelClass,
  primaryButtonClass,
} from "@/lib/ui";

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

type CsvStats = {
  rows: number;
  columns: number;
};

// Files above this size skip the quick preview; the server still validates them.
const INSPECT_LIMIT_BYTES = 100 * 1024 * 1024;

/**
 * Streams a CSV and counts data rows and header columns without loading the
 * whole file into memory. Quoted fields (including embedded newlines) are
 * handled. This is only a preview: the backend remains the source of truth.
 */
async function inspectCsv(
  file: File,
  isCancelled: () => boolean,
): Promise<CsvStats | null> {
  if (file.size > INSPECT_LIMIT_BYTES || typeof file.stream !== "function") {
    return null;
  }

  const reader = file.stream().getReader();
  const decoder = new TextDecoder("utf-8");

  let inQuotes = false;
  let records = 0;
  let columns = 0;
  let headerDone = false;
  let lineHasContent = false;
  let firstChunk = true;

  function process(text: string) {
    for (let i = 0; i < text.length; i += 1) {
      const char = text[i];

      if (char === '"') {
        inQuotes = !inQuotes;
        lineHasContent = true;
        continue;
      }

      if (char === "\n" && !inQuotes) {
        if (lineHasContent) {
          records += 1;
          headerDone = true;
        }

        lineHasContent = false;
        continue;
      }

      if (char === "\r") {
        continue;
      }

      if (!headerDone) {
        if (!lineHasContent) {
          columns = 1;
        }

        if (char === "," && !inQuotes) {
          columns += 1;
        }
      }

      lineHasContent = true;
    }
  }

  try {
    for (;;) {
      const { done, value } = await reader.read();

      if (isCancelled()) {
        await reader.cancel();
        return null;
      }

      if (done) {
        process(decoder.decode());
        break;
      }

      let text = decoder.decode(value, { stream: true });

      if (firstChunk) {
        text = text.replace(/^\uFEFF/, "");
        firstChunk = false;
      }

      process(text);
    }
  } catch {
    return null;
  }

  if (lineHasContent) {
    records += 1;
  }

  if (records === 0 || columns === 0) {
    return null;
  }

  return { rows: Math.max(records - 1, 0), columns };
}

/** Upload with real progress events (fetch cannot report upload progress). */
function uploadWithProgress(
  url: string,
  formData: FormData,
  onProgress: (percent: number) => void,
): Promise<{ status: number; data: unknown }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();

    xhr.open("POST", url);
    xhr.withCredentials = true;

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      let data: unknown = null;

      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        // Non-JSON body; callers fall back to generic messages.
      }

      resolve({ status: xhr.status, data });
    };

    xhr.onerror = () => reject(new Error("Network error"));
    xhr.onabort = () => reject(new Error("Upload aborted"));

    xhr.send(formData);
  });
}

/* ------------------------------------------------------------------ */
/* Small pieces                                                        */
/* ------------------------------------------------------------------ */

function CloudUploadIcon() {
  return (
    <svg
      viewBox="0 0 64 64"
      fill="none"
      className="h-16 w-16 drop-shadow-[0_0_18px_rgba(129,140,248,0.55)]"
      aria-hidden="true"
    >
      <defs>
        <linearGradient
          id="cloudGradient"
          x1="8"
          y1="12"
          x2="56"
          y2="52"
          gradientUnits="userSpaceOnUse"
        >
          <stop stopColor="#7DD3FC" />
          <stop offset="1" stopColor="#A78BFA" />
        </linearGradient>
      </defs>
      <path
        d="M19 47c-6.1 0-11-4.5-11-10.3 0-5 3.7-9.200 8.700-10.100C18.400 19.300 24.400 14 32 14c8.300 0 15 6 15.900 13.800C53 28.700 56 32.700 56 37.400 56 42.700 51.200 47 45.300 47"
        stroke="url(#cloudGradient)"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M32 52V32M24.500 38.500 32 31l7.500 7.500"
        stroke="url(#cloudGradient)"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function Spinner() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      className="h-4 w-4 animate-spin"
      aria-hidden="true"
    >
      <circle
        cx="12"
        cy="12"
        r="9"
        stroke="currentColor"
        strokeOpacity="0.3"
        strokeWidth="3"
      />
      <path
        d="M21 12a9 9 0 0 0-9-9"
        stroke="currentColor"
        strokeWidth="3"
        strokeLinecap="round"
      />
    </svg>
  );
}

function Dot() {
  return (
    <span aria-hidden="true" className="mx-2 text-slate-600">
      •
    </span>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export default function DatasetsPage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();

  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [stats, setStats] = useState<CsvStats | null>(null);
  const [inspecting, setInspecting] = useState(false);

  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [dragging, setDragging] = useState(false);

  const [error, setError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const inspectId = useRef(0);

  const loadDatasets = useCallback(async () => {
    try {
      const response = await apiFetch(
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
        setLoadError("Project not found.");
        return;
      }

      if (!response.ok) {
        setLoadError("Unable to load datasets.");
        return;
      }

      const data: Dataset[] = await response.json();

      setDatasets(data);
      setLoadError(null);
    } catch {
      setLoadError("Unable to connect to the EvoMind API.");
    } finally {
      setLoading(false);
    }
  }, [params.id, router]);

  useEffect(() => {
    // Initial synchronization with the persisted backend dataset state.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadDatasets();
  }, [loadDatasets]);

  function retryLoad() {
    setLoading(true);
    setLoadError(null);
    void loadDatasets();
  }

  function clearFile() {
    inspectId.current += 1;

    setFile(null);
    setStats(null);
    setInspecting(false);
    setName("");
    setError(null);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  function selectFile(selected: File | null) {
    if (!selected) {
      return;
    }

    const lowerName = selected.name.toLowerCase();

    if (!lowerName.endsWith(".csv")) {
      setError("EvoMind currently accepts CSV datasets only.");
      return;
    }

    if (selected.size === 0) {
      setError("That file is empty. Choose a CSV that contains data.");
      return;
    }

    setFile(selected);
    setError(null);
    setStats(null);
    setInspecting(true);

    if (!name.trim()) {
      setName(selected.name.replace(/\.csv$/i, ""));
    }

    // Quick local preview of rows / columns (does not block the UI).
    inspectId.current += 1;
    const currentId = inspectId.current;

    inspectCsv(selected, () => inspectId.current !== currentId).then(
      (result) => {
        if (inspectId.current === currentId) {
          setStats(result);
          setInspecting(false);
        }
      },
    );
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    selectFile(event.target.files?.[0] ?? null);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();

    setDragging(false);

    selectFile(event.dataTransfer.files?.[0] ?? null);
  }

  function handleDragLeave(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();

    // Ignore leave events fired when moving over child elements.
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }

    setDragging(false);
  }

  async function handleUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (uploading) {
      return;
    }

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
    setProgress(0);
    setError(null);

    const formData = new FormData();

    formData.append("name", trimmedName);

    formData.append("file", file);

    // Keep the button locked while the next page loads.
    let navigating = false;

    try {
      const { status, data } = await uploadWithProgress(
        `${API_BASE_URL}/api/v1/projects/${params.id}/datasets`,
        formData,
        setProgress,
      );

      if (status === 401) {
        navigating = true;
        router.replace("/login");
        return;
      }

      if (status === 404) {
        setError("Project not found.");
        return;
      }

      if (status < 200 || status >= 300) {
        setError(
          getErrorMessage(
            (data as { detail?: unknown } | null)?.detail,
            "Dataset upload failed.",
          ),
        );

        return;
      }

      const created = data as Dataset | null;

      if (!created?.id) {
        setError(
          "The upload finished, but the server response was unexpected.",
        );
        return;
      }

      navigating = true;

      router.push(`/projects/${params.id}/datasets/${created.id}`);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      if (!navigating) {
        setUploading(false);
      }
    }
  }

  const canSubmit = Boolean(file) && name.trim().length > 0 && !uploading;

  return (
    <main
      className="min-h-screen bg-[#05070f] text-white"
      style={pageBackgroundStyle}
    >
      <WorkflowHeader
        currentStep={2}
        backHref={`/projects/${params.id}`}
        size="narrow"
      />

      <section className="mx-auto w-full max-w-3xl px-6 py-10 sm:py-12">
        <div>
          <h1 className="text-3xl font-bold tracking-tight sm:text-[34px]">
            Upload Your Dataset
          </h1>

          <p className="mt-2 max-w-2xl text-[15px] leading-6 text-slate-400">
            Drag and drop your CSV file or browse from your device. EvoMind will
            use it for analysis and controlled machine-learning experimentation.
          </p>
        </div>

        <form onSubmit={handleUpload} className="mt-8">
          {/* Dropzone */}
          <div
            onDragEnter={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`relative flex min-h-[280px] flex-col items-center justify-center overflow-hidden rounded-2xl border-[1.5px] border-dashed px-6 py-10 text-center transition duration-200 ${
              dragging
                ? "border-violet-300 bg-violet-500/10 shadow-[0_0_60px_-10px_rgba(139,92,246,0.55)]"
                : "border-violet-400/45 bg-[#0a0f1f]/90"
            }`}
          >
            <div className="pointer-events-none absolute left-1/2 top-1/2 h-56 w-56 -translate-x-1/2 -translate-y-1/2 rounded-full bg-violet-600/15 blur-[80px]" />

            <div className="relative flex flex-col items-center">
              <CloudUploadIcon />

              <h2 className="mt-5 text-base font-semibold text-white">
                {dragging
                  ? "Drop your CSV to add it"
                  : "Drag & drop CSV file here"}
              </h2>

              <p className="mt-1 text-sm text-slate-400">or</p>

              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="mt-4 inline-flex h-12 min-w-[240px] items-center justify-center rounded-xl border border-white/20 bg-linear-to-r from-blue-500 to-violet-500 px-6 text-sm font-semibold text-white shadow-[0_0_32px_rgba(99,102,241,0.45)] transition hover:brightness-110 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-300/70 focus-visible:ring-offset-2 focus-visible:ring-offset-[#0a0f1f]"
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

              <p className="mt-4 text-xs text-slate-500">CSV format</p>
            </div>
          </div>

          {/* Selected file */}
          {file && (
            <div
              className={`${panelClass} mt-4 flex items-center gap-4 p-4 sm:p-5`}
            >
              <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-linear-to-br from-blue-500 to-blue-600 text-white shadow-[0_0_24px_rgba(59,130,246,0.4)]">
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  className="h-6 w-6"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M7 3h7l4 4v14H7z" />
                  <path d="M14 3v5h5" />
                  <path d="M9.5 13h5M9.5 16h5" />
                </svg>
              </div>

              <div className="min-w-0 flex-1">
                <p className="truncate text-base font-semibold text-white">
                  {file.name}
                </p>

                <p className="mt-0.5 text-sm text-slate-400" aria-live="polite">
                  {formatBytes(file.size)}

                  {inspecting && (
                    <>
                      <Dot />
                      <span className="text-slate-500">Reading file...</span>
                    </>
                  )}

                  {stats && (
                    <>
                      <Dot />
                      {stats.rows.toLocaleString()}{" "}
                      {stats.rows === 1 ? "row" : "rows"}
                      <Dot />
                      {stats.columns.toLocaleString()}{" "}
                      {stats.columns === 1 ? "column" : "columns"}
                    </>
                  )}
                </p>
              </div>

              <button
                type="button"
                onClick={clearFile}
                disabled={uploading}
                aria-label="Remove selected file"
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white/10 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
              >
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  className="h-4 w-4"
                  aria-hidden="true"
                >
                  <path d="m7 7 10 10M17 7 7 17" />
                </svg>
              </button>

              <div
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-500 text-white shadow-[0_0_18px_rgba(16,185,129,0.45)]"
                title="File ready"
              >
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="h-4 w-4"
                  aria-hidden="true"
                >
                  <path d="m5 12.5 4.500 4.500L19 7.500" />
                </svg>
              </div>
            </div>
          )}

          {/* Dataset name */}
          {file && (
            <div className={`${panelClass} mt-4 p-5`}>
              <label
                htmlFor="dataset-name"
                className="text-[15px] font-medium text-slate-100"
              >
                Dataset Name
              </label>

              <p className="mt-1 text-xs text-slate-500">
                A readable name for this dataset inside the project.
              </p>

              <input
                id="dataset-name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                required
                maxLength={255}
                autoComplete="off"
                className={`${fieldClass} mt-3 h-12`}
                placeholder="Customer Churn"
              />
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="mt-4 flex items-start gap-3 rounded-xl border border-rose-400/20 bg-rose-400/[0.06] px-4 py-3 text-sm text-rose-300"
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="mt-0.5 h-4 w-4 shrink-0"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="9" />
                <path d="M12 8v5M12 16.5v.01" />
              </svg>
              <span>{error}</span>
            </div>
          )}

          {/* Actions */}
          <div className="mt-6 flex flex-col items-stretch gap-3 sm:flex-row sm:items-center sm:justify-between">
            <p className="text-xs text-slate-500" aria-live="polite">
              {uploading
                ? progress >= 100
                  ? "Upload complete. Finishing up..."
                  : `Uploading ${progress}%`
                : file
                  ? "The file is uploaded when you continue."
                  : "Choose a CSV file to continue."}
            </p>

            <button
              type="submit"
              disabled={!canSubmit}
              className={`${primaryButtonClass} h-14 text-base sm:w-72`}
            >
              {uploading ? (
                <>
                  <Spinner />
                  Uploading...
                </>
              ) : (
                "Next →"
              )}
            </button>
          </div>

          {uploading && (
            <div
              className="mt-3 h-1.5 overflow-hidden rounded-full bg-white/[0.06]"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={progress}
              aria-label="Upload progress"
            >
              <div
                className="h-full rounded-full bg-linear-to-r from-violet-400 to-blue-400 transition-[width] duration-200"
                style={{ width: `${progress}%` }}
              />
            </div>
          )}
        </form>

        {/* Existing datasets */}
        <section className="mt-14" aria-label="Existing datasets">
          <div className="flex items-end justify-between border-b border-white/[0.06] pb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Existing datasets
              </h2>

              <p className="mt-1 text-xs text-slate-500">
                Previously uploaded datasets remain available as project
                resources.
              </p>
            </div>

            {!loading && !loadError && (
              <span className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-1 text-xs tabular-nums text-slate-400">
                {datasets.length}
              </span>
            )}
          </div>

          {loading && (
            <div className="mt-4 space-y-3" aria-label="Loading datasets">
              {[1, 2].map((item) => (
                <div
                  key={item}
                  className={`${panelClass} flex animate-pulse items-center gap-4 p-4`}
                >
                  <div className="h-11 w-11 rounded-xl bg-white/[0.06]" />
                  <div className="flex-1 space-y-2">
                    <div className="h-3.5 w-40 rounded bg-white/[0.07]" />
                    <div className="h-3 w-64 max-w-full rounded bg-white/[0.05]" />
                  </div>
                  <div className="h-6 w-20 rounded-full bg-white/[0.06]" />
                </div>
              ))}
            </div>
          )}

          {!loading && loadError && (
            <div
              role="alert"
              className="mt-4 flex flex-col gap-3 rounded-xl border border-rose-400/20 bg-rose-400/[0.06] p-4 text-sm text-rose-300 sm:flex-row sm:items-center sm:justify-between"
            >
              <span>{loadError}</span>

              <button
                type="button"
                onClick={retryLoad}
                className="inline-flex h-9 items-center justify-center rounded-lg border border-rose-300/25 bg-rose-400/10 px-4 text-sm font-medium text-rose-100 transition hover:bg-rose-400/20"
              >
                Try again
              </button>
            </div>
          )}

          {!loading && !loadError && datasets.length === 0 && (
            <div className="mt-4 rounded-2xl border border-dashed border-white/10 px-6 py-10 text-center">
              <p className="text-sm font-medium text-slate-300">
                No datasets yet
              </p>

              <p className="mt-1 text-sm text-slate-500">
                No datasets have been uploaded for this project yet.
              </p>
            </div>
          )}

          {!loading && !loadError && datasets.length > 0 && (
            <div className="mt-4 space-y-3">
              {datasets.map((dataset) => (
                <Link
                  key={dataset.id}
                  href={`/projects/${params.id}/datasets/${dataset.id}`}
                  className={`${panelClass} group flex flex-col gap-4 p-4 transition duration-200 hover:-translate-y-0.5 hover:border-violet-400/30 hover:shadow-[0_14px_40px_-16px_rgba(124,92,255,0.4)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-400/60 sm:flex-row sm:items-center`}
                >
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-blue-400/20 bg-blue-500/10 text-blue-300">
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      className="h-5 w-5"
                      stroke="currentColor"
                      strokeWidth="1.7"
                      aria-hidden="true"
                    >
                      <ellipse cx="12" cy="5" rx="7" ry="3" />

                      <path d="M5 5v7c0 1.700 3.100 3 7 3s7-1.300 7-3V5" />
                      <path d="M5 12v7c0 1.700 3.100 3 7 3s7-1.300 7-3v-7" />
                    </svg>
                  </div>

                  <div className="min-w-0 flex-1">
                    <h3 className="truncate text-sm font-semibold text-white transition group-hover:text-violet-200">
                      {dataset.name}
                    </h3>

                    {dataset.latest_version && (
                      <p className="mt-1 truncate text-xs text-slate-400">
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

                    <span className="text-xs text-slate-500">
                      {dataset.version_count}{" "}
                      {dataset.version_count === 1 ? "version" : "versions"}
                    </span>

                    <span
                      aria-hidden="true"
                      className="text-violet-300 transition group-hover:translate-x-1"
                    >
                      →
                    </span>
                  </div>
                </Link>
              ))}
            </div>
          )}
        </section>
      </section>
    </main>
  );
}
