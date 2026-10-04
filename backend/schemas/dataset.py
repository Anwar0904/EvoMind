import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DatasetVersionResponse(BaseModel):
    id: uuid.UUID
    dataset_id: uuid.UUID

    version_number: int

    original_filename: str
    sha256: str

    size_bytes: int
    row_count: int
    column_count: int

    status: str

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True,
    )


class DatasetResponse(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID

    name: str
    created_at: datetime

    latest_version: DatasetVersionResponse | None = None

    version_count: int = 0


class DatasetDetailResponse(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID

    name: str
    created_at: datetime

    latest_version: DatasetVersionResponse | None = None

    version_count: int

    versions: list[DatasetVersionResponse]
