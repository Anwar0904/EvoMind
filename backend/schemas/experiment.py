import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ResourceLimitsRequest(BaseModel):
    timeout_seconds: int = Field(ge=1)
    memory_limit_mb: int = Field(ge=1)
    cpu_threads: int = Field(ge=1)


class ExperimentCreateRequest(BaseModel):
    dataset_version_id: uuid.UUID
    pipeline_version_id: uuid.UUID
    evaluation_protocol_id: uuid.UUID

    random_seed: int = Field(
        ge=0,
        le=4_294_967_295,
    )

    resource_limits: ResourceLimitsRequest

    parent_experiment_ids: list[uuid.UUID] = Field(
        default_factory=list,
    )

    generation: int = Field(
        default=0,
        ge=0,
    )

    retry_of_experiment_id: uuid.UUID | None = None


class ResourceLimitsResponse(BaseModel):
    timeout_seconds: int
    memory_limit_mb: int
    cpu_threads: int


class ExperimentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    dataset_version_id: uuid.UUID
    run_id: uuid.UUID
    pipeline_version_id: uuid.UUID
    evaluation_protocol_id: uuid.UUID

    schema_version: str
    random_seed: int

    resource_limits: ResourceLimitsResponse
    parent_experiment_ids: list[uuid.UUID]

    generation: int
    retry_of_experiment_id: uuid.UUID | None

    status: str

    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
