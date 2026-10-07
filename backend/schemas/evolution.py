import uuid
from datetime import datetime

from pydantic import field_validator, BaseModel, Field


class EvolutionRunCreate(BaseModel):
    dataset_version_id: uuid.UUID
    pipeline_version_id: uuid.UUID
    evaluation_protocol_id: uuid.UUID

    strategy: str = "mutation_only"

    offspring_per_parent: int = Field(
        default=2,
        ge=1,
        le=20,
    )

    survivor_count: int = Field(
        default=2,
        ge=1,
        le=20,
    )

    max_generations: int = Field(
        default=5,
        ge=1,
        le=100,
        description=(
            "Generation ceiling; evaluation or search-time bounds may stop "
            "the run before this many generations complete."
        ),
    )

    crossover_per_pair: int = Field(
        default=0,
        ge=0,
        le=10,
    )

    max_evaluations: int = Field(
        default=20,
        ge=1,
        le=1000,
    )

    timeout_seconds: float = Field(
        default=30,
        gt=0,
        le=300,
    )

    search_timeout_seconds: float = Field(
        default=180,
        gt=0,
        le=3600,
    )

    random_seed: int = Field(
        default=42,
        ge=0,
        le=(2**32 - 1),
    )


class EvolutionRunResponse(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID

    dataset_version_id: uuid.UUID
    pipeline_version_id: uuid.UUID
    evaluation_protocol_id: uuid.UUID

    search_id: uuid.UUID

    strategy: str
    schema_version: str
    configuration: dict

    random_seed: int

    status: str

    completed_generations: int
    total_evaluations: int

    best_f1_macro: float | None
    best_pipeline_id: str | None

    stop_reason: str | None
    last_error: str | None

    @field_validator("last_error")
    @classmethod
    def safe_last_error(cls, value):
        return "The task could not complete. Review the configuration and try again." if value else value


    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    updated_at: datetime

    model_config = {
        "from_attributes": True,
    }


class EvolutionJobResponse(BaseModel):
    id: uuid.UUID
    evolution_run_id: uuid.UUID
    job_type: str
    status: str
    attempt_count: int
    max_attempts: int
    last_error: str | None

    @field_validator("last_error")
    @classmethod
    def safe_last_error(cls, value):
        return "The task could not complete. Review the configuration and try again." if value else value

    created_at: datetime
    finished_at: datetime | None

    model_config = {
        "from_attributes": True,
    }


class EvolutionProgressResponse(BaseModel):
    evolution_run_id: uuid.UUID
    search_id: uuid.UUID

    status: str
    job_status: str

    completed_generations: int
    max_generations: int

    total_evaluations: int
    max_evaluations: int

    best_f1_macro: float | None
    best_pipeline_id: str | None

    stop_reason: str | None
    error: str | None

    @field_validator("error")
    @classmethod
    def safe_error(cls, value):
        return "The task could not complete. Review the configuration and try again." if value else value



class EvolutionBestCandidateResponse(BaseModel):
    pipeline_id: str
    pipeline: dict
    metrics: dict
    converged: bool


class EvolutionGenerationSummaryResponse(BaseModel):
    generation: int
    candidate_count: int
    successful_count: int
    failed_count: int
    survivor_count: int
    new_evaluations: int
    total_evaluations: int
    best_f1_macro: float | None


class EvolutionResultResponse(BaseModel):
    search_id: uuid.UUID
    status: str
    result_available: bool

    stop_reason: str | None
    duration_seconds: float | None
    total_evaluations: int

    best_candidate: EvolutionBestCandidateResponse | None

    generations: list[
        EvolutionGenerationSummaryResponse
    ]

    error: str | None

    @field_validator("error")
    @classmethod
    def safe_error(cls, value):
        return "The task could not complete. Review the configuration and try again." if value else value
