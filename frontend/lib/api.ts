export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ??
  "http://localhost:8000";

export type User = {
  id: string;
  email: string;
  created_at: string;
};

export type Project = {
  id: string;
  owner_id: string;
  name: string;
  description: string | null;
  status: string;
  created_at: string;
  updated_at: string;
};


export type DatasetVersion = {
  id: string;
  dataset_id: string;
  version_number: number;
  original_filename: string;
  sha256: string;
  size_bytes: number;
  row_count: number;
  column_count: number;
  status: string;
  created_at: string;
};

export type Dataset = {
  id: string;
  project_id: string;
  name: string;
  created_at: string;

  latest_version: DatasetVersion | null;

  version_count: number;
};

export type DatasetDetail = Dataset & {
  versions: DatasetVersion[];
};

export type DatasetColumnProfile = {
  name: string;
  dtype: string;
  observed_count: number;
  unique_observed_count: number;
};

export type MissingValueProfile = {
  count: number;
  percentage: number;
};

export type DatasetSchemaProfile = {
  numeric_columns: string[];
  categorical_columns: string[];
  boolean_columns: string[];
  datetime_columns: string[];
  unsupported_columns: string[];
};

export type DatasetQualityProfile = {
  missing_values: Record<string, MissingValueProfile>;
  duplicate_rows: number;
  constant_columns: string[];
  all_missing_columns: string[];
};

export type DatasetAnalysis = {
  schema_version: string;
  row_count: number;
  column_count: number;
  schema: DatasetSchemaProfile;
  quality: DatasetQualityProfile;
  columns: DatasetColumnProfile[];
};


export type DatasetMLConfiguration = {
  id: string;
  project_id: string;
  dataset_version_id: string;
  schema_version: string;
  task_type: string;
  target_column: string;
  numeric_columns: string[];
  categorical_columns: string[];
  created_at: string;
};

export type PipelineVersion = {
  id: string;
  project_id: string;
  dataset_version_id: string;
  schema_version: string;
  specification: Record<string, unknown>;
  created_at: string;
};

export type EvaluationProtocol = {
  id: string;
  project_id: string;
  dataset_version_id: string;
  schema_version: string;
  validation_fraction: number;
  created_at: string;
};

export type ResearchConfigurationCreateResponse = {
  ml_configuration: DatasetMLConfiguration;
  pipeline_version: PipelineVersion;
  evaluation_protocol: EvaluationProtocol;
};

export type ExperimentResourceLimits = {
  timeout_seconds: number;
  memory_limit_mb: number;
  cpu_threads: number;
};

export type Experiment = {
  id: string;
  project_id: string;
  dataset_version_id: string;
  run_id: string;
  pipeline_version_id: string;
  evaluation_protocol_id: string;
  schema_version: string;
  random_seed: number;
  resource_limits: ExperimentResourceLimits;
  parent_experiment_ids: string[];
  generation: number;
  retry_of_experiment_id: string | null;
  status: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
};

export type ExperimentValidationMetrics = {
  accuracy: number;
  f1_macro: number;
};

export type ExperimentTerminalError = {
  code: string;
  message: string;
};

export type ExperimentTerminalResult = {
  schema_version: string;
  experiment_id: string;
  project_id: string;
  run_id: string;
  status: string;
  finished_at: string;
  duration_seconds: number;
  validation_metrics: ExperimentValidationMetrics | null;
  error: ExperimentTerminalError | null;
};

export type ExperimentResultEnvelope = {
  experiment_id: string;
  experiment_status: string;
  job_status: string | null;
  result_available: boolean;
  result: ExperimentTerminalResult | null;
  job_error: string | null;
};

export type EvolutionRun = {
  id: string;
  project_id: string;

  dataset_version_id: string;
  pipeline_version_id: string;
  evaluation_protocol_id: string;

  search_id: string;

  strategy: string;
  schema_version: string;
  configuration: {
    offspring_per_parent: number;
    survivor_count: number;
    max_generations: number;
    crossover_per_pair: number;
    max_evaluations: number;
    timeout_seconds: number;
    search_timeout_seconds: number;
    random_seed: number;
  };

  random_seed: number;
  status: string;

  completed_generations: number;
  total_evaluations: number;

  best_f1_macro: number | null;
  best_pipeline_id: string | null;

  stop_reason: string | null;
  last_error: string | null;

  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string;
};

export type EvolutionProgress = {
  evolution_run_id: string;
  search_id: string;

  status: string;
  job_status: string;

  completed_generations: number;
  max_generations: number;

  total_evaluations: number;
  max_evaluations: number;

  best_f1_macro: number | null;
  best_pipeline_id: string | null;

  stop_reason: string | null;
  error: string | null;
};

export type EvolutionGenerationSummary = {
  generation: number;
  candidate_count: number;
  successful_count: number;
  failed_count: number;
  survivor_count: number;
  new_evaluations: number;
  total_evaluations: number;
  best_f1_macro: number | null;
};

export type EvolutionBestCandidate = {
  pipeline_id: string;
  pipeline: Record<string, unknown>;
  metrics: Record<string, number>;
  converged: boolean;
};

export type EvolutionResult = {
  search_id: string;
  status: string;
  result_available: boolean;

  stop_reason: string | null;
  duration_seconds: number | null;
  total_evaluations: number;

  best_candidate: EvolutionBestCandidate | null;
  generations: EvolutionGenerationSummary[];

  error: string | null;
};

export class EvolutionApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function evolutionRequest<T>(projectId: string, suffix = "", init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_BASE_URL}/api/v1/projects/${projectId}/evolution-runs${suffix}`, {
    ...init,
    credentials: "include",
    cache: "no-store",
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new EvolutionApiError(response.status,
      typeof data?.detail === "string" ? data.detail : "Unable to load evolution state.");
  }
  return data as T;
}

export const fetchEvolutionRuns = (projectId: string, signal?: AbortSignal) =>
  evolutionRequest<EvolutionRun[]>(projectId, "", { signal });
export const fetchEvolutionRun = (projectId: string, runId: string, signal?: AbortSignal) =>
  evolutionRequest<EvolutionRun>(projectId, `/${runId}`, { signal });
export const fetchEvolutionProgress = (projectId: string, runId: string, signal?: AbortSignal) =>
  evolutionRequest<EvolutionProgress>(projectId, `/${runId}/progress`, { signal });
export const fetchEvolutionResult = (projectId: string, runId: string, signal?: AbortSignal) =>
  evolutionRequest<EvolutionResult>(projectId, `/${runId}/result`, { signal });

export type EvolutionRunCreate = Pick<EvolutionRun,
  "dataset_version_id" | "pipeline_version_id" | "evaluation_protocol_id" | "strategy" | "random_seed"
> & EvolutionRun["configuration"];

export const createEvolutionRun = (projectId: string, request: EvolutionRunCreate) =>
  evolutionRequest<EvolutionRun>(projectId, "", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
