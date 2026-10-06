import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class RegisterModelRequest(BaseModel):
    evolution_run_id: uuid.UUID


class RegisteredModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    dataset_version_id: uuid.UUID
    evolution_run_id: uuid.UUID
    search_id: uuid.UUID
    model_id: uuid.UUID
    schema_version: str
    pipeline_id: str
    pipeline_sha256: str
    model_manifest_sha256: str
    source_search_sha256: str
    source_final_sha256: str
    test_protocol_id: str
    validation_metrics: dict
    final_test_metrics: dict
    status: str
    model_link_created_at: datetime
    final_evaluation_created_at: datetime
    created_at: datetime
    updated_at: datetime
    retired_at: datetime | None
