import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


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


class DatasetColumnProfileResponse(BaseModel):
    name: str
    dtype: str
    observed_count: int
    unique_observed_count: int


class MissingValueProfileResponse(BaseModel):
    count: int
    percentage: float


class DatasetSchemaProfileResponse(BaseModel):
    numeric_columns: list[str]
    categorical_columns: list[str]
    boolean_columns: list[str]
    datetime_columns: list[str]
    unsupported_columns: list[str]


class DatasetQualityProfileResponse(BaseModel):
    missing_values: dict[str, MissingValueProfileResponse]
    duplicate_rows: int
    constant_columns: list[str]
    all_missing_columns: list[str]


class DatasetAnalysisResponse(BaseModel):
    schema_version: str
    row_count: int
    column_count: int

    detected_schema: DatasetSchemaProfileResponse = Field(
        alias="schema",
        serialization_alias="schema",
    )

    quality: DatasetQualityProfileResponse
    columns: list[DatasetColumnProfileResponse]

    model_config = ConfigDict(
        populate_by_name=True,
    )
