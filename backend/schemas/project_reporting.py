import uuid
from datetime import datetime

from pydantic import BaseModel


class ProjectDatasetSummary(BaseModel):
    dataset_count: int
    dataset_version_count: int


class ProjectExperimentSummary(BaseModel):
    total: int
    queued: int
    running: int
    completed: int
    failed: int


class ProjectEvolutionSummary(BaseModel):
    total: int
    queued: int
    running: int
    completed: int
    failed: int

    best_validation_f1_macro: float | None
    best_pipeline_id: str | None
    best_evolution_run_id: uuid.UUID | None


class ProjectModelSummary(BaseModel):
    total: int
    registered: int
    retired: int

    latest_model_id: uuid.UUID | None
    latest_registered_model_id: uuid.UUID | None


class ProjectRecentExperiment(BaseModel):
    id: uuid.UUID
    status: str
    dataset_version_id: uuid.UUID
    created_at: datetime
    finished_at: datetime | None


class ProjectRecentEvolutionRun(BaseModel):
    id: uuid.UUID
    status: str
    dataset_version_id: uuid.UUID
    completed_generations: int
    total_evaluations: int
    best_f1_macro: float | None
    best_pipeline_id: str | None
    created_at: datetime
    finished_at: datetime | None


class ProjectRecentModel(BaseModel):
    id: uuid.UUID
    model_id: uuid.UUID
    evolution_run_id: uuid.UUID
    status: str
    validation_metrics: dict
    final_test_metrics: dict
    created_at: datetime
    retired_at: datetime | None


class ProjectReport(BaseModel):
    schema_version: str

    project_id: uuid.UUID
    project_name: str
    project_status: str

    generated_at: datetime

    datasets: ProjectDatasetSummary
    experiments: ProjectExperimentSummary
    evolution: ProjectEvolutionSummary
    models: ProjectModelSummary

    recent_experiments: list[ProjectRecentExperiment]
    recent_evolution_runs: list[ProjectRecentEvolutionRun]
    recent_models: list[ProjectRecentModel]

    limitations: list[str]
