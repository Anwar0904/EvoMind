"use client";

import { apiFetch } from "@/lib/http";

import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import MetricCard from "@/components/metric-card";
import PrimaryButton from "@/components/primary-button";
import WorkflowHeader from "@/components/workflow-header";
import {
  API_BASE_URL,
  DatasetAnalysis,
  DatasetDetail,
  Experiment,
  ResearchConfigurationCreateResponse,
  createEvolutionRun,
  EvolutionApiError,
} from "@/lib/api";

type ModelChoice = "logistic_regression" | "random_forest";

function buildPipeline(model: ModelChoice, scaler: "standard" | "none") {
  const preprocessing = {
    numeric: {
      imputer: "median",
      scaler,
    },
    categorical: {
      imputer: "most_frequent",
      encoder: "one_hot",
      handle_unknown: "ignore",
    },
  };

  if (model === "random_forest") {
    return {
      schema_version: "1.0",
      task_type: "classification",
      preprocessing,
      model: {
        name: "random_forest",
        hyperparameters: {
          n_estimators: 200,
          max_depth: null,
          min_samples_leaf: 1,
          max_features: "sqrt",
          class_weight: null,
          random_state: 42,
        },
      },
    };
  }

  return {
    schema_version: "1.0",
    task_type: "classification",
    preprocessing,
    model: {
      name: "logistic_regression",
      hyperparameters: {
        C: 1.0,
        max_iter: 300,
        class_weight: null,
      },
    },
  };
}

export default function ConfigureSearchPage() {
  const params = useParams<{
    id: string;
    datasetId: string;
  }>();

  const router = useRouter();

  const [dataset, setDataset] = useState<DatasetDetail | null>(null);
  const [analysis, setAnalysis] = useState<DatasetAnalysis | null>(null);

  const [targetColumn, setTargetColumn] = useState("");
  const [numericColumns, setNumericColumns] = useState<string[]>([]);

  const [modelChoice, setModelChoice] = useState<ModelChoice>(
    "logistic_regression",
  );

  const [scaler, setScaler] = useState<"standard" | "none">("standard");

  const [validationFraction, setValidationFraction] = useState(0.2);

  const [randomSeed, setRandomSeed] = useState(42);
  const [executionMode, setExecutionMode] = useState("experiment");
  const [maxGenerations, setMaxGenerations] = useState(5);
  const [maxEvaluations, setMaxEvaluations] = useState(20);
  const [searchTimeout, setSearchTimeout] = useState(180);
  const [timeoutSeconds, setTimeoutSeconds] = useState(120);
  const [memoryLimitMb, setMemoryLimitMb] = useState(512);
  const [cpuThreads, setCpuThreads] = useState(1);

  const [loading, setLoading] = useState(true);
  const [starting, setStarting] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const loadConfigurationContext = useCallback(async () => {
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
        setError("This dataset does not contain a usable version.");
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
            : "Unable to analyze the dataset.",
        );

        return;
      }

      const analysisData: DatasetAnalysis = await analysisResponse.json();

      setAnalysis(analysisData);

      setTargetColumn("");
      setNumericColumns(analysisData.schema.numeric_columns);
    } catch {
      setError("Unable to connect to the EvoMind API.");
    } finally {
      setLoading(false);
    }
  }, [params.id, params.datasetId, router]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadConfigurationContext();
  }, [loadConfigurationContext]);

  const allColumns = useMemo(
    () => analysis?.columns.map((column) => column.name) ?? [],
    [analysis],
  );

  const availableNumericColumns = useMemo(
    () =>
      (analysis?.schema.numeric_columns ?? []).filter(
        (column) => column !== targetColumn,
      ),
    [analysis, targetColumn],
  );

  const categoricalColumns = useMemo(
    () =>
      allColumns.filter(
        (column) => column !== targetColumn && !numericColumns.includes(column),
      ),
    [allColumns, targetColumn, numericColumns],
  );

  const selectedTargetProfile = useMemo(
    () => analysis?.columns.find((column) => column.name === targetColumn) ?? null,
    [analysis, targetColumn],
  );

  const targetLooksHighCardinality = useMemo(() => {
    if (!selectedTargetProfile || !analysis || analysis.row_count === 0) {
      return false;
    }

    const uniquenessRatio =
      selectedTargetProfile.unique_observed_count / analysis.row_count;

    return selectedTargetProfile.unique_observed_count > 20 && uniquenessRatio > 0.5;
  }, [selectedTargetProfile, analysis]);

  function handleTargetChange(column: string) {
    setTargetColumn(column);

    if (!column) {
      setNumericColumns(analysis?.schema.numeric_columns ?? []);
      return;
    }

    setNumericColumns(
      (analysis?.schema.numeric_columns ?? []).filter(
        (name) => name !== column,
      ),
    );
  }

  function toggleNumericColumn(column: string) {
    setNumericColumns((current) =>
      current.includes(column)
        ? current.filter((item) => item !== column)
        : [...current, column],
    );
  }

  async function handleStart(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!dataset?.latest_version || !analysis) {
      setError("Dataset configuration is unavailable.");
      return;
    }

    if (!targetColumn) {
      setError("Choose a target column.");
      return;
    }

    if (targetLooksHighCardinality) {
      setError(
        "The selected target appears continuous or too high-cardinality for the current classification workflow.",
      );
      return;
    }

    setStarting(true);
    setError(null);

    try {
      const configurationResponse = await apiFetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}/research-configurations`,
        {
          method: "POST",
          credentials: "include",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            dataset_version_id: dataset.latest_version.id,
            task_type: "classification",
            target_column: targetColumn,
            numeric_columns: numericColumns,
            categorical_columns: categoricalColumns,
            pipeline_specification: buildPipeline(modelChoice, scaler),
            validation_fraction: validationFraction,
          }),
        },
      );

      if (configurationResponse.status === 401) {
        router.replace("/login");
        return;
      }

      if (!configurationResponse.ok) {
        const data = await configurationResponse.json().catch(() => null);

        setError(
          typeof data?.detail === "string"
            ? data.detail
            : "Unable to create research configuration.",
        );

        return;
      }

      const configuration: ResearchConfigurationCreateResponse =
        await configurationResponse.json();

      if (executionMode === "evolution") {
        const run = await createEvolutionRun(params.id, {
          dataset_version_id: dataset.latest_version.id,
          pipeline_version_id: configuration.pipeline_version.id,
          evaluation_protocol_id: configuration.evaluation_protocol.id,
          strategy: "mutation_only",
          offspring_per_parent: 1,
          survivor_count: 1,
          max_generations: maxGenerations,
          crossover_per_pair: 0,
          max_evaluations: maxEvaluations,
          timeout_seconds: timeoutSeconds,
          search_timeout_seconds: searchTimeout,
          random_seed: randomSeed,
        });
        router.push(`/projects/${params.id}/evolution/${run.id}`);
        return;
      }

      const experimentResponse = await apiFetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}/experiments`,
        {
          method: "POST",
          credentials: "include",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            dataset_version_id: dataset.latest_version.id,
            pipeline_version_id: configuration.pipeline_version.id,
            evaluation_protocol_id: configuration.evaluation_protocol.id,
            random_seed: randomSeed,
            resource_limits: {
              timeout_seconds: timeoutSeconds,
              memory_limit_mb: memoryLimitMb,
              cpu_threads: cpuThreads,
            },
            parent_experiment_ids: [],
            generation: 0,
            retry_of_experiment_id: null,
          }),
        },
      );

      if (experimentResponse.status === 401) {
        router.replace("/login");
        return;
      }

      if (!experimentResponse.ok) {
        const data = await experimentResponse.json().catch(() => null);

        setError(
          typeof data?.detail === "string"
            ? data.detail
            : "Unable to queue experiment.",
        );

        return;
      }

      const experiment: Experiment = await experimentResponse.json();

      router.push(`/projects/${params.id}/experiments/${experiment.id}`);
    } catch (cause) {
      if (cause instanceof EvolutionApiError && cause.status === 401) {
        router.replace("/login");
        return;
      }
      setError(cause instanceof Error ? cause.message : "Unable to connect to the EvoMind API.");
    } finally {
      setStarting(false);
    }
  }

  if (loading) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={3}
          backHref={`/projects/${params.id}/datasets/${params.datasetId}/analysis`}
        />

        <div className="mx-auto max-w-5xl px-6 py-20 text-center">
          <div className="mx-auto h-12 w-12 animate-pulse rounded-2xl border border-violet-400/20 bg-violet-500/10" />

          <p className="mt-6 text-sm text-slate-500">
            Preparing dataset configuration…
          </p>
        </div>
      </main>
    );
  }

  if (!analysis || !dataset?.latest_version) {
    return (
      <main className="min-h-screen bg-[#070b16] text-white">
        <WorkflowHeader
          currentStep={3}
          backHref={`/projects/${params.id}/datasets/${params.datasetId}/analysis`}
        />

        <section className="mx-auto max-w-4xl px-6 py-16">
          <div className="ev-panel p-8 text-center">
            <h1 className="text-2xl font-semibold">
              Configuration Unavailable
            </h1>

            <p className="mt-3 text-sm text-slate-500">
              {error ?? "Dataset analysis could not be loaded."}
            </p>
          </div>
        </section>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-[#070b16] text-white">
      <WorkflowHeader
        currentStep={3}
        backHref={`/projects/${params.id}/datasets/${params.datasetId}/analysis`}
      />

      <section className="mx-auto w-full max-w-6xl px-6 py-10 sm:py-12">
        <div>
          <p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">
            Configure Search
          </p>

          <h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">
            Configure Baseline Experiment
          </h1>

          <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-500">
            Define the target, feature roles, pipeline, evaluation split, and
            bounded compute settings for this exact dataset version.
          </p>
        </div>

        <div className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            value={analysis.row_count.toLocaleString()}
            label="Rows"
          />

          <MetricCard value={analysis.column_count} label="Columns" />

          <MetricCard
            value={`v${dataset.latest_version.version_number}`}
            label="Dataset Version"
          />

          <MetricCard value="F1 Macro" label="Primary Metric" />
        </div>

        <form
          onSubmit={handleStart}
          className="mt-6 grid gap-6 lg:grid-cols-[1.05fr_0.95fr]"
        >
          <div className="space-y-6">
            <section className="ev-panel overflow-hidden">
              <div className="border-b border-white/[0.06] px-6 py-5">
                <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                  Dataset Roles
                </p>

                <h2 className="mt-2 text-lg font-semibold">
                  Target & Features
                </h2>
              </div>

              <div className="space-y-6 p-6">
                <div>
                  <label
                    htmlFor="target"
                    className="text-xs font-medium text-slate-300"
                  >
                    Target column
                  </label>

                  <select
                    id="target"
                    value={targetColumn}
                    onChange={(event) => handleTargetChange(event.target.value)}
                    className="ev-input mt-2 w-full"
                  >
                    <option value="" disabled>
                      Select classification target…
                    </option>
                    {allColumns.map((column) => (
                      <option key={column} value={column}>
                        {column}
                      </option>
                    ))}
                  </select>

                  {targetLooksHighCardinality && (
                    <div className="mt-3 rounded-lg border border-amber-400/15 bg-amber-400/[0.045] p-3">
                      <p className="text-xs font-medium text-amber-300">
                        This column may not be suitable for classification.
                      </p>
                      <p className="mt-1 text-[11px] leading-5 text-slate-500">
                        It contains{" "}
                        {selectedTargetProfile?.unique_observed_count.toLocaleString()}{" "}
                        unique values across {analysis.row_count.toLocaleString()} rows.
                        EvoMind currently supports classification only, so continuous
                        regression targets should not be used here.
                      </p>
                    </div>
                  )}

                  <p className="mt-2 text-[11px] text-slate-600">
                    EvoMind never guesses the prediction target.
                  </p>
                </div>

                <div>
                  <div className="flex items-center justify-between gap-3">
                    <p className="text-xs font-medium text-slate-300">
                      Numeric features
                    </p>

                    <span className="text-[11px] text-slate-600">
                      {numericColumns.length} selected
                    </span>
                  </div>

                  <div className="mt-3 grid gap-2 sm:grid-cols-2">
                    {availableNumericColumns.map((column) => (
                      <label
                        key={column}
                        className="flex cursor-pointer items-center gap-3 rounded-lg border border-white/[0.06] bg-white/[0.018] px-4 py-3"
                      >
                        <input
                          type="checkbox"
                          checked={numericColumns.includes(column)}
                          onChange={() => toggleNumericColumn(column)}
                        />

                        <span className="text-sm text-slate-400">{column}</span>
                      </label>
                    ))}
                  </div>
                </div>

                <div>
                  <p className="text-xs font-medium text-slate-300">
                    Categorical features
                  </p>

                  <div className="mt-3 flex flex-wrap gap-2">
                    {categoricalColumns.map((column) => (
                      <span
                        key={column}
                        className="rounded-md border border-blue-400/10 bg-blue-400/[0.04] px-2.5 py-1.5 text-xs text-blue-300"
                      >
                        {column}
                      </span>
                    ))}
                  </div>

                  <p className="mt-3 text-[11px] leading-5 text-slate-600">
                    All non-target features not explicitly selected as numeric
                    are resolved as categorical by the current research
                    contract.
                  </p>
                </div>
              </div>
            </section>

            <section className="ev-panel overflow-hidden">
              <div className="border-b border-white/[0.06] px-6 py-5">
                <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                  Pipeline
                </p>

                <h2 className="mt-2 text-lg font-semibold">
                  Baseline Candidate
                </h2>
              </div>

              <div className="grid gap-5 p-6 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="model"
                    className="text-xs font-medium text-slate-300"
                  >
                    Model
                  </label>

                  <select
                    id="model"
                    value={modelChoice}
                    onChange={(event) =>
                      setModelChoice(event.target.value as ModelChoice)
                    }
                    className="ev-input mt-2 w-full"
                  >
                    <option value="logistic_regression">
                      Logistic Regression
                    </option>

                    <option value="random_forest">Random Forest</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="scaler"
                    className="text-xs font-medium text-slate-300"
                  >
                    Numeric scaling
                  </label>

                  <select
                    id="scaler"
                    value={scaler}
                    onChange={(event) =>
                      setScaler(event.target.value as "standard" | "none")
                    }
                    className="ev-input mt-2 w-full"
                  >
                    <option value="standard">Standard scaling</option>

                    <option value="none">No scaling</option>
                  </select>
                </div>
              </div>
            </section>
          </div>

          <div className="space-y-6">
            <section className="ev-panel overflow-hidden">
              <div className="border-b border-white/[0.06] px-6 py-5">
                <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                  Evaluation
                </p>

                <h2 className="mt-2 text-lg font-semibold">
                  Reproducibility Controls
                </h2>
              </div>

              <div className="space-y-5 p-6">
                <div>
                  <label
                    htmlFor="validation"
                    className="text-xs font-medium text-slate-300"
                  >
                    Validation fraction
                  </label>

                  <input
                    id="validation"
                    type="number"
                    min="0.1"
                    max="0.5"
                    step="0.05"
                    value={validationFraction}
                    onChange={(event) =>
                      setValidationFraction(Number(event.target.value))
                    }
                    className="ev-input mt-2 w-full"
                  />
                </div>

                <div>
                  <label
                    htmlFor="seed"
                    className="text-xs font-medium text-slate-300"
                  >
                    Random seed
                  </label>

                  <input
                    id="seed"
                    type="number"
                    min="0"
                    max="4294967295"
                    value={randomSeed}
                    onChange={(event) =>
                      setRandomSeed(Number(event.target.value))
                    }
                    className="ev-input mt-2 w-full"
                  />
                </div>

                <div className="rounded-xl border border-violet-400/10 bg-violet-500/[0.035] p-4">
                  <p className="text-xs font-medium text-violet-300">
                    Primary objective
                  </p>

                  <p className="mt-1 text-lg font-semibold">F1 Macro</p>

                  <p className="mt-2 text-[11px] leading-5 text-slate-600">
                    Accuracy is reported as a secondary validation metric.
                  </p>
                </div>
              </div>
            </section>

            <section className="ev-panel overflow-hidden">
              <div className="border-b border-white/[0.06] px-6 py-5">
                <p className="text-xs font-medium uppercase tracking-[0.16em] text-violet-400">
                  Resources
                </p>

                <h2 className="mt-2 text-lg font-semibold">Execution Limits</h2>
              </div>

              <div className="space-y-4 p-6">
                <div>
                  <label
                    htmlFor="timeout"
                    className="text-xs font-medium text-slate-300"
                  >
                    {executionMode === "evolution" ? "Candidate timeout (seconds)" : "Timeout (seconds)"}
                  </label>

                  <input
                    id="timeout"
                    type="number"
                    min="1"
                    max="300"
                    value={timeoutSeconds}
                    onChange={(event) =>
                      setTimeoutSeconds(Number(event.target.value))
                    }
                    className="ev-input mt-2 w-full"
                  />
                </div>

                {executionMode === "experiment" && <><div>
                  <label
                    htmlFor="memory"
                    className="text-xs font-medium text-slate-300"
                  >
                    Memory limit (MB)
                  </label>

                  <input
                    id="memory"
                    type="number"
                    min="1"
                    max="1024"
                    value={memoryLimitMb}
                    onChange={(event) =>
                      setMemoryLimitMb(Number(event.target.value))
                    }
                    className="ev-input mt-2 w-full"
                  />
                </div>

                <div>
                  <label
                    htmlFor="cpu"
                    className="text-xs font-medium text-slate-300"
                  >
                    CPU threads
                  </label>

                  <input
                    id="cpu"
                    type="number"
                    min="1"
                    max="2"
                    value={cpuThreads}
                    onChange={(event) =>
                      setCpuThreads(Number(event.target.value))
                    }
                    className="ev-input mt-2 w-full"
                  />
                </div></>}
              </div>
            </section>

            {error && (
              <div className="rounded-xl border border-rose-400/20 bg-rose-400/[0.05] p-4 text-sm text-rose-300">
                {error}
              </div>
            )}

            <section className="ev-panel p-6">
              <label htmlFor="execution-mode" className="text-sm font-medium text-slate-200">Execution mode</label>
              <select id="execution-mode" className="ev-input mt-2 w-full" value={executionMode} onChange={event => setExecutionMode(event.target.value)}>
                <option value="experiment">Single experiment</option>
                <option value="evolution">Evolution search</option>
              </select>
              {executionMode === "evolution" && <div className="mt-4 space-y-4">
                <p className="text-xs leading-5 text-slate-400">Mutation-only search starts from this baseline with one offspring per parent and one survivor. Limits are ceilings; the search may stop earlier.</p>
                <div><label htmlFor="max-generations" className="text-xs text-slate-300">Maximum generations</label><input id="max-generations" type="number" min={1} max={100} required value={maxGenerations} onChange={event => setMaxGenerations(Number(event.target.value))} className="ev-input mt-2 w-full" /></div>
                <div><label htmlFor="max-evaluations" className="text-xs text-slate-300">Maximum evaluations</label><input id="max-evaluations" type="number" min={1} max={1000} required value={maxEvaluations} onChange={event => setMaxEvaluations(Number(event.target.value))} className="ev-input mt-2 w-full" /></div>
                <div><label htmlFor="search-timeout" className="text-xs text-slate-300">Search time budget (seconds)</label><input id="search-timeout" type="number" min={1} max={3600} required value={searchTimeout} onChange={event => setSearchTimeout(Number(event.target.value))} className="ev-input mt-2 w-full" /></div>
                <p className="text-xs text-slate-500">The execution timeout above applies to each candidate evaluation.</p>
              </div>}
            </section>

            <PrimaryButton
              type="submit"
              disabled={starting || !targetColumn || targetLooksHighCardinality}
              className="w-full justify-center"
            >
              {starting ? "Queuing Run…" : executionMode === "evolution" ? "Start Evolution Search →" : "Start Experiment →"}
            </PrimaryButton>

            <p className="text-center text-[11px] leading-5 text-slate-700">
              Starting creates immutable research configuration records and
              queues the selected run for background execution.
            </p>
          </div>
        </form>
      </section>
    </main>
  );
}
