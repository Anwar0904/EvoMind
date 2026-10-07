"use client";

import { apiFetch } from "@/lib/http";

import Link from "@/components/app-link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import MetricCard from "@/components/metric-card";
import PrimaryButton from "@/components/primary-button";
import WorkflowHeader from "@/components/workflow-header";
import { API_BASE_URL, DatasetAnalysis, DatasetDetail } from "@/lib/api";

function AnalysisVisual() {
  return (
    <div className="relative mx-auto flex h-44 w-44 items-center justify-center">
      <div className="absolute inset-0 rounded-full bg-violet-500/10 blur-3xl" />

      <div className="absolute h-32 w-32 animate-pulse rounded-full border border-violet-400/20" />

      <div className="absolute h-24 w-24 rounded-full border border-blue-400/20" />

      <div className="absolute h-16 w-16 rounded-2xl border border-violet-300/30 bg-gradient-to-br from-violet-500/20 to-blue-500/20 shadow-[0_0_45px_rgba(124,58,237,0.22)]" />

      <svg
        viewBox="0 0 24 24"
        fill="none"
        className="relative z-10 h-8 w-8 text-violet-300"
        stroke="currentColor"
        strokeWidth="1.6"
      >
        <path d="M4 19V8m5 11V5m6 14v-8m5 8V3" />
      </svg>
    </div>
  );
}

function SchemaGroup({ title, columns }: { title: string; columns: string[] }) {
  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.018] p-4">
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs font-medium text-slate-300">{title}</p>

        <span className="text-[11px] text-slate-600">{columns.length}</span>
      </div>

      <div className="mt-3 flex flex-wrap gap-2">
        {columns.length === 0 ? (
          <span className="text-xs text-slate-700">None detected</span>
        ) : (
          columns.map((column) => (
            <span
              key={column}
              className="rounded-md border border-violet-400/10 bg-violet-500/[0.05] px-2 py-1 text-[11px] text-slate-400"
            >
              {column}
            </span>
          ))
        )}
      </div>
    </div>
  );
}

export default function DatasetAnalysisPage() {
  const params = useParams<{
    id: string;
    datasetId: string;
  }>();

  const router = useRouter();

  const [dataset, setDataset] = useState<DatasetDetail | null>(null);

  const [analysis, setAnalysis] = useState<DatasetAnalysis | null>(null);

  const [loading, setLoading] = useState(true);

  const [error, setError] = useState<string | null>(null);

  const loadAndAnalyze = useCallback(async () => {
    setLoading(true);
    setError(null);

    try {
      const datasetResponse = await apiFetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}/datasets/${params.datasetId}`,
        {
          credentials: "include",
        },
      );

      if (datasetResponse.status === 401) {
        router.replace("/login");
        return;
      }

      if (datasetResponse.status === 404) {
        setError("Dataset not found.");
        return;
      }

      if (!datasetResponse.ok) {
        setError("Unable to load dataset.");
        return;
      }

      const datasetData: DatasetDetail = await datasetResponse.json();

      setDataset(datasetData);

      const version = datasetData.latest_version;

      if (!version) {
        setError(
          "This dataset does not contain a version that can be analyzed.",
        );
        return;
      }

      const analysisResponse = await apiFetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}/datasets/${params.datasetId}/versions/${version.version_number}/analyze`,
        {
          method: "POST",
          credentials: "include",
        },
      );

      if (analysisResponse.status === 401) {
        router.replace("/login");
        return;
      }

      if (!analysisResponse.ok) {
        const data = await analysisResponse.json().catch(() => null);

        setError(
          typeof data?.detail === "string"
            ? data.detail
            : "Dataset analysis failed.",
        );

        return;
      }

      const analysisData: DatasetAnalysis = await analysisResponse.json();

      setAnalysis(analysisData);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setLoading(false);
    }
  }, [params.id, params.datasetId, router]);

  useEffect(() => {
    // Synchronize this route with the persisted dataset
    // and execute the real analysis endpoint once mounted.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadAndAnalyze();
  }, [loadAndAnalyze]);

  const totalMissing = useMemo(() => {
    if (!analysis) {
      return 0;
    }

    return Object.values(analysis.quality.missing_values).reduce(
      (total, item) => total + item.count,
      0,
    );
  }, [analysis]);

  const missingColumns = useMemo(() => {
    if (!analysis) {
      return [];
    }

    return Object.entries(analysis.quality.missing_values)
      .filter(([, value]) => value.count > 0)
      .sort((a, b) => b[1].percentage - a[1].percentage);
  }, [analysis]);

  const typedColumnCount = useMemo(() => {
    if (!analysis) {
      return 0;
    }

    return (
      analysis.schema.numeric_columns.length +
      analysis.schema.categorical_columns.length +
      analysis.schema.boolean_columns.length +
      analysis.schema.datetime_columns.length
    );
  }, [analysis]);

  if (loading) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={3}
          backHref={`/projects/${params.id}/datasets/${params.datasetId}`}
        />

        <section className="mx-auto flex min-h-[calc(100vh-64px)] max-w-5xl flex-col items-center justify-center px-6 py-16 text-center">
          <AnalysisVisual />

          <p className="mt-8 text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
            Dataset Analysis
          </p>

          <h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">
            Analyzing Your Dataset
          </h1>

          <p className="mt-3 max-w-lg text-sm leading-6 text-slate-500">
            EvoMind is profiling schema, data types, missing values, duplicates,
            and column characteristics using the research engine.
          </p>

          <div className="mt-8 w-full max-w-md overflow-hidden rounded-full bg-white/[0.05]">
            <div className="h-1.5 w-2/3 animate-pulse rounded-full bg-gradient-to-r from-violet-500 to-blue-500" />
          </div>

          <p className="mt-4 text-[11px] text-slate-700">
            No metrics are displayed until the real analysis response completes.
          </p>
        </section>
      </main>
    );
  }

  if (!analysis) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={3}
          backHref={`/projects/${params.id}/datasets/${params.datasetId}`}
        />

        <section className="mx-auto max-w-4xl px-6 py-16">
          <div className="ev-panel p-8 text-center">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-rose-400/20 bg-rose-400/[0.06] text-rose-300">
              !
            </div>

            <h1 className="mt-5 text-2xl font-semibold">
              Analysis Could Not Complete
            </h1>

            <p className="mx-auto mt-3 max-w-xl text-sm leading-6 text-slate-500">
              {error ?? "The dataset analysis result is unavailable."}
            </p>

            <div className="mt-7 flex flex-wrap justify-center gap-3">
              <Link
                href={`/projects/${params.id}/datasets/${params.datasetId}`}
                className="ev-secondary-button min-h-11 px-5 py-2.5 text-sm"
              >
                Back to Dataset
              </Link>

              <button
                type="button"
                onClick={() => void loadAndAnalyze()}
                className="ev-primary-button min-h-11 px-5 py-2.5 text-sm font-medium"
              >
                Retry Analysis
              </button>
            </div>
          </div>
        </section>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      <WorkflowHeader
        currentStep={3}
        backHref={`/projects/${params.id}/datasets/${params.datasetId}`}
      />

      <section className="mx-auto w-full max-w-6xl px-6 py-10 sm:py-12">
        <div className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-3">
              <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
                Dataset Analysis
              </p>

              <span className="rounded-md border border-emerald-400/20 bg-emerald-400/[0.07] px-2 py-1 text-[10px] font-medium text-emerald-300">
                Analysis complete
              </span>
            </div>

            <h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">
              Analysis Results
            </h1>

            <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
              {dataset?.name ?? "Dataset"}
              {" · "}
              version {dataset?.latest_version?.version_number}
            </p>
          </div>

          <button
            type="button"
            onClick={() => void loadAndAnalyze()}
            className="ev-secondary-button min-h-11 px-4 py-2.5 text-sm"
          >
            Re-run Analysis
          </button>
        </div>

        <div className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            value={analysis.row_count.toLocaleString()}
            label="Rows"
          />

          <MetricCard value={analysis.column_count} label="Columns" />

          <MetricCard value={typedColumnCount} label="Typed Columns" />

          <MetricCard
            value={totalMissing.toLocaleString()}
            label="Missing Values"
          />
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-[1.05fr_0.95fr]">
          <section className="ev-panel overflow-hidden">
            <div className="border-b border-white/[0.06] px-5 py-5 sm:px-6">
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                Detected Schema
              </p>

              <h2 className="mt-2 text-lg font-semibold">Column Types</h2>

              <p className="mt-1 text-sm text-slate-500">
                Structural types detected by the research profiling engine.
              </p>
            </div>

            <div className="grid gap-3 p-5 sm:grid-cols-2 sm:p-6">
              <SchemaGroup
                title="Numeric"
                columns={analysis.schema.numeric_columns}
              />

              <SchemaGroup
                title="Categorical"
                columns={analysis.schema.categorical_columns}
              />

              <SchemaGroup
                title="Boolean"
                columns={analysis.schema.boolean_columns}
              />

              <SchemaGroup
                title="Datetime"
                columns={analysis.schema.datetime_columns}
              />

              {analysis.schema.unsupported_columns.length > 0 && (
                <div className="sm:col-span-2">
                  <SchemaGroup
                    title="Unsupported"
                    columns={analysis.schema.unsupported_columns}
                  />
                </div>
              )}
            </div>
          </section>

          <section className="ev-panel overflow-hidden">
            <div className="border-b border-white/[0.06] px-5 py-5 sm:px-6">
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                Quality
              </p>

              <h2 className="mt-2 text-lg font-semibold">Data Quality</h2>

              <p className="mt-1 text-sm text-slate-500">
                Deterministic quality findings from the uploaded version.
              </p>
            </div>

            <div className="divide-y divide-white/[0.055]">
              <QualityRow
                label="Duplicate rows"
                value={analysis.quality.duplicate_rows.toLocaleString()}
                healthy={analysis.quality.duplicate_rows === 0}
              />

              <QualityRow
                label="Constant columns"
                value={analysis.quality.constant_columns.length}
                healthy={analysis.quality.constant_columns.length === 0}
              />

              <QualityRow
                label="All-missing columns"
                value={analysis.quality.all_missing_columns.length}
                healthy={analysis.quality.all_missing_columns.length === 0}
              />

              <QualityRow
                label="Columns with missing data"
                value={missingColumns.length}
                healthy={missingColumns.length === 0}
              />
            </div>
          </section>
        </div>

        {missingColumns.length > 0 && (
          <section className="ev-panel mt-6 overflow-hidden">
            <div className="border-b border-white/[0.06] px-5 py-5 sm:px-6">
              <p className="text-xs font-medium uppercase tracking-[0.16em] text-amber-300">
                Missing Data
              </p>

              <h2 className="mt-2 text-lg font-semibold">
                Missing Value Profile
              </h2>
            </div>

            <div className="divide-y divide-white/[0.055]">
              {missingColumns.map(([column, profile]) => (
                <div
                  key={column}
                  className="grid gap-3 px-5 py-4 sm:grid-cols-[1fr_auto_auto] sm:items-center sm:px-6"
                >
                  <p className="text-sm text-slate-300">{column}</p>

                  <p className="text-xs text-slate-500">
                    {profile.count.toLocaleString()} missing
                  </p>

                  <span className="w-fit rounded-md border border-amber-400/15 bg-amber-400/[0.05] px-2 py-1 text-[11px] text-amber-300">
                    {profile.percentage.toFixed(2)}%
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}

        <section className="ev-panel mt-6 overflow-hidden">
          <div className="border-b border-white/[0.06] px-5 py-5 sm:px-6">
            <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
              Column Profile
            </p>

            <h2 className="mt-2 text-lg font-semibold">Dataset Structure</h2>

            <p className="mt-1 text-sm text-slate-500">
              Observed and unique values for every column returned by the
              profiler.
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left">
              <thead>
                <tr className="border-b border-white/[0.06] bg-white/[0.015]">
                  <th className="px-6 py-3 text-[10px] font-medium uppercase tracking-[0.14em] text-slate-600">
                    Column
                  </th>

                  <th className="px-6 py-3 text-[10px] font-medium uppercase tracking-[0.14em] text-slate-600">
                    Type
                  </th>

                  <th className="px-6 py-3 text-[10px] font-medium uppercase tracking-[0.14em] text-slate-600">
                    Observed
                  </th>

                  <th className="px-6 py-3 text-[10px] font-medium uppercase tracking-[0.14em] text-slate-600">
                    Unique
                  </th>

                  <th className="px-6 py-3 text-[10px] font-medium uppercase tracking-[0.14em] text-slate-600">
                    Coverage
                  </th>
                </tr>
              </thead>

              <tbody className="divide-y divide-white/[0.045]">
                {analysis.columns.map((column) => {
                  const coverage =
                    analysis.row_count > 0
                      ? (column.observed_count / analysis.row_count) * 100
                      : 0;

                  return (
                    <tr
                      key={column.name}
                      className="transition hover:bg-white/[0.018]"
                    >
                      <td className="px-6 py-4 text-sm font-medium text-slate-300">
                        {column.name}
                      </td>

                      <td className="px-6 py-4">
                        <span className="rounded-md border border-blue-400/10 bg-blue-400/[0.04] px-2 py-1 font-mono text-[10px] text-blue-300">
                          {column.dtype}
                        </span>
                      </td>

                      <td className="px-6 py-4 text-xs text-slate-500">
                        {column.observed_count.toLocaleString()}
                      </td>

                      <td className="px-6 py-4 text-xs text-slate-500">
                        {column.unique_observed_count.toLocaleString()}
                      </td>

                      <td className="px-6 py-4">
                        <div className="flex items-center gap-3">
                          <div className="h-1.5 w-20 overflow-hidden rounded-full bg-white/[0.05]">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-violet-500 to-blue-500"
                              style={{
                                width: `${Math.min(100, coverage)}%`,
                              }}
                            />
                          </div>

                          <span className="text-[11px] text-slate-600">
                            {coverage.toFixed(1)}%
                          </span>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {(analysis.quality.constant_columns.length > 0 ||
          analysis.quality.all_missing_columns.length > 0) && (
          <section className="mt-6 rounded-xl border border-amber-400/15 bg-amber-400/[0.035] p-5">
            <p className="text-xs font-medium text-amber-300">
              Review recommended
            </p>

            <p className="mt-2 text-sm leading-6 text-slate-500">
              The profiler detected columns that may require review before ML
              configuration. EvoMind will not silently remove or reinterpret
              them.
            </p>

            {analysis.quality.constant_columns.length > 0 && (
              <p className="mt-3 text-xs text-slate-600">
                Constant: {analysis.quality.constant_columns.join(", ")}
              </p>
            )}

            {analysis.quality.all_missing_columns.length > 0 && (
              <p className="mt-2 text-xs text-slate-600">
                All missing: {analysis.quality.all_missing_columns.join(", ")}
              </p>
            )}
          </section>
        )}

        <div className="mt-8 flex flex-col gap-4 border-t border-white/[0.06] pt-6 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-xs font-medium text-slate-300">
              Analysis schema v{analysis.schema_version}
            </p>

            <p className="mt-1 text-[11px] text-slate-700">
              Generated from the exact immutable dataset version shown above.
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            <Link
              href={`/projects/${params.id}/datasets/${params.datasetId}`}
              className="ev-secondary-button min-h-11 px-5 py-2.5 text-sm"
            >
              Back to Dataset
            </Link>

            <PrimaryButton
              href={`/projects/${params.id}/datasets/${params.datasetId}/configure`}
              className="min-w-[190px]"
            >
              Configure Search →
            </PrimaryButton>
          </div>
        </div>
      </section>
    </main>
  );
}

function QualityRow({
  label,
  value,
  healthy,
}: {
  label: string;
  value: number | string;
  healthy: boolean;
}) {
  return (
    <div className="flex items-center justify-between gap-4 px-5 py-4 sm:px-6">
      <div className="flex items-center gap-3">
        <span
          className={`
            flex
            h-6
            w-6
            items-center
            justify-center
            rounded-full
            text-[10px]
            ${
              healthy
                ? "bg-emerald-400/10 text-emerald-300"
                : "bg-amber-400/10 text-amber-300"
            }
          `}
        >
          {healthy ? "✓" : "!"}
        </span>

        <span className="text-sm text-slate-400">{label}</span>
      </div>

      <span className="text-sm font-medium text-slate-200">{value}</span>
    </div>
  );
}
