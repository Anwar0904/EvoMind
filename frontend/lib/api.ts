import { apiFetch } from "@/lib/http";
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

export type GuidanceSchedule = {
  policy: string;
  request_proposals: boolean;
  max_proposals: number;
  reason: string;
  measured_count: number | null;
  parent_count: number | null;
  remaining_evaluations: number | null;
  remaining_calls: number | null;
  evaluation_cap: number | null;
  reserved_descendant_evaluations: number | null;
};

export type AgentProposal = {
  generation: number;
  attempt_index: number;
  parent_index: number;
  proposal_status: string;
  pipeline_id: string | null;
  admitted: boolean;
  error_type: string | null;
  evaluation_status: string;
  first_evaluated_generation: number | null;
  evaluation_predates_proposal: boolean;
  metrics: Record<string, number> | null;
  converged: boolean | null;
  evaluated_descendant_ids: string[];
};

export type GenerationAgentActivity = {
  generation: number;
  feedback_format: string;
  guidance: GuidanceSchedule | null;
  proposal_attempt_count: number;
  proposed_count: number;
  skipped_duplicate_count: number;
  failed_count: number;
  admitted_count: number;
  new_evaluations: number;
  total_evaluations: number;
};

export type WinnerAttribution = {
  pipeline_id: string | null;
  origin: Record<string, unknown> | null;
  llm_ancestor_proposal_ids: string[];
  metrics: Record<string, number> | null;
  evaluation_recorded: boolean;
};

export type SearchAgentObservability = {
  evolution_run_id: string;
  search_id: string;
  status: string;
  llm_enabled: boolean;
  scheduling_policy: string;
  feedback_format: string;
  completed_generations: number;
  total_evaluations: number;
  generations: GenerationAgentActivity[];
  proposals: AgentProposal[];
  winner: WinnerAttribution;
  recorded_unique_evaluations: number;
  evaluations_outside_completed_history: number;
  provider_telemetry_available: boolean;
  limitations: string[];
};

export class EvolutionApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function evolutionRequest<T>(projectId: string, suffix = "", init: RequestInit = {}): Promise<T> {
  const response = await apiFetch(`${API_BASE_URL}/api/v1/projects/${projectId}/evolution-runs${suffix}`, {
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
export const fetchSearchAgentObservability = (projectId: string, runId: string, signal?: AbortSignal) =>
  evolutionRequest<SearchAgentObservability>(projectId, `/${runId}/agent-observability`, { signal });

export type EvolutionRunCreate = Pick<EvolutionRun,
  "dataset_version_id" | "pipeline_version_id" | "evaluation_protocol_id" | "strategy" | "random_seed"
> & EvolutionRun["configuration"];

export const createEvolutionRun = (projectId: string, request: EvolutionRunCreate) =>
  evolutionRequest<EvolutionRun>(projectId, "", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });

export type StudyResourceAccounting = {
  reserved_fits: number;
  actual_fits: number | null;
  recorded_case_fits: number;
  reserved_calls: number;
  actual_calls: number | null;
  recorded_case_calls: number;
};

export type StudyBatch = StudyResourceAccounting & {
  dataset: string;
  status: string;
  planned_cases: number;
  saved_cases: number;
  missing_cases: number;
};

export type StudyProposalSummary = {
  attempts: number;
  admitted: number;
  admitted_completed: number;
  admitted_failed: number;
  admitted_without_recorded_evaluation: number;
  admitted_completed_nonconverged: number;
};

export type StudyComparison = {
  baseline: string;
  usable: boolean;
  excluded_reason: string | null;
  missing_strategies: string[];
  llm_minus_baseline: number | null;
};

export type StudyCaseObservability = {
  dataset: string;
  joint_seed: number;
  scores: Record<string, number | null>;
  comparisons: StudyComparison[];
  actual_fits: number;
  actual_provider_calls: number;
  recorded_provider_seconds: number;
  provider_status_counts: Record<string, number>;
  rejection_reason_counts: Record<string, number>;
  proposal_counts: StudyProposalSummary;
  winner_pipeline_id: string | null;
  winner_llm_ancestor_proposal_ids: string[];
  limitations: string[];
};

export type StudyComparisonSummary = {
  dataset: string;
  baseline: string;
  planned_runs: number;
  paired_runs: number;
  excluded_runs: number;
  excluded_reason_counts: Record<string, number>;
  mean_llm_minus_baseline: number | null;
  sample_std_delta: number | null;
  llm_wins: number;
  baseline_wins: number;
  ties: number;
  practical_reference: number;
};

export type StudyRuntime = {
  provider: string | null;
  model_requested: string | null;
  model_identity_status: string | null;
  model_name: string | null;
  model_digest: string | null;
  timeout_seconds: number | null;
  schema_enforcement: string | null;
};

export type LLMGuidanceStudyObservability = {
  schema_version: string;
  study_id: string;
  runtime: StudyRuntime;
  resources: StudyResourceAccounting;
  batches: StudyBatch[];
  cases: StudyCaseObservability[];
  summaries: StudyComparisonSummary[];
  limitations: string[];
};

export class StudyApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function fetchLLMGuidanceStudyObservability(signal?: AbortSignal): Promise<LLMGuidanceStudyObservability> {
  const response = await apiFetch(`${API_BASE_URL}/api/v1/research/llm-guidance-study/observability`, {
    credentials: "include", cache: "no-store", signal,
  });
  if (!response.ok) throw new StudyApiError(response.status, "Unable to load recorded study evidence.");
  return response.json();
}

export type RegisteredModel = {
  id: string;
  project_id: string;
  dataset_version_id: string;
  evolution_run_id: string;
  search_id: string;
  model_id: string;
  schema_version: string;
  pipeline_id: string;
  pipeline_sha256: string;
  model_manifest_sha256: string;
  source_search_sha256: string;
  source_final_sha256: string;
  test_protocol_id: string;
  validation_metrics: Record<string, number>;
  final_test_metrics: Record<string, number>;
  status: string;
  model_link_created_at: string;
  final_evaluation_created_at: string;
  created_at: string;
  updated_at: string;
  retired_at: string | null;
};

export class ModelRegistryApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function modelRegistryRequest<T>(projectId: string, suffix = "", init: RequestInit = {}): Promise<T> {
  const response = await apiFetch(`${API_BASE_URL}/api/v1/projects/${projectId}/model-registry${suffix}`, {
    ...init, credentials: "include", cache: "no-store",
  });
  if (!response.ok) throw new ModelRegistryApiError(response.status, "Unable to load model registry evidence.");
  return response.json();
}

export const fetchRegisteredModels = (projectId: string, signal?: AbortSignal) =>
  modelRegistryRequest<RegisteredModel[]>(projectId, "", { signal });
export const fetchRegisteredModel = (projectId: string, modelId: string, signal?: AbortSignal) =>
  modelRegistryRequest<RegisteredModel>(projectId, `/${modelId}`, { signal });
export const registerModel = (projectId: string, evolutionRunId: string) =>
  modelRegistryRequest<RegisteredModel>(projectId, "/register", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ evolution_run_id: evolutionRunId }),
  });
export const retireModel = (projectId: string, modelId: string) =>
  modelRegistryRequest<RegisteredModel>(projectId, `/${modelId}/retire`, { method: "POST" });

export type ProjectDatasetSummary = { dataset_count: number; dataset_version_count: number };
export type ProjectExperimentSummary = { total: number; queued: number; running: number; completed: number; failed: number };
export type ProjectEvolutionSummary = ProjectExperimentSummary & {
  best_validation_f1_macro: number | null; best_pipeline_id: string | null; best_evolution_run_id: string | null;
};
export type ProjectModelSummary = {
  total: number; registered: number; retired: number; latest_model_id: string | null; latest_registered_model_id: string | null;
};
export type ProjectRecentExperiment = {
  id: string; status: string; dataset_version_id: string; created_at: string; finished_at: string | null;
};
export type ProjectRecentEvolutionRun = ProjectRecentExperiment & {
  completed_generations: number; total_evaluations: number; best_f1_macro: number | null; best_pipeline_id: string | null;
};
export type ProjectRecentModel = {
  id: string; model_id: string; evolution_run_id: string; status: string;
  validation_metrics: Record<string, number>; final_test_metrics: Record<string, number>;
  created_at: string; retired_at: string | null;
};
export type ProjectReport = {
  schema_version: string; project_id: string; project_name: string; project_status: string; generated_at: string;
  datasets: ProjectDatasetSummary; experiments: ProjectExperimentSummary; evolution: ProjectEvolutionSummary; models: ProjectModelSummary;
  recent_experiments: ProjectRecentExperiment[]; recent_evolution_runs: ProjectRecentEvolutionRun[];
  recent_models: ProjectRecentModel[]; limitations: string[];
};
export class ProjectReportApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}
export async function fetchProjectReport(projectId: string, signal?: AbortSignal): Promise<ProjectReport> {
  const response = await apiFetch(`${API_BASE_URL}/api/v1/projects/${projectId}/report`, {
    credentials: "include", cache: "no-store", signal,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ProjectReportApiError(response.status,
    typeof data?.detail === "string" ? data.detail : "Unable to load project report.");
  return data as ProjectReport;
}

export async function downloadProjectReport(projectId: string): Promise<Blob> {
  const response = await apiFetch(`${API_BASE_URL}/api/v1/projects/${projectId}/report/export`, {
    credentials: "include", cache: "no-store",
  });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new ProjectReportApiError(response.status,
      typeof data?.detail === "string" ? data.detail : "Unable to export project report.");
  }
  return response.blob();
}
