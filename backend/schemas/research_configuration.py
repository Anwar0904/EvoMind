import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ResearchConfigurationCreateRequest(BaseModel):
    dataset_version_id: uuid.UUID

    task_type: Literal["classification"] = "classification"

    target_column: str = Field(
        min_length=1,
        max_length=255,
    )

    numeric_columns: list[str]
    categorical_columns: list[str]

    pipeline_specification: dict[str, Any]

    validation_fraction: float = Field(
        gt=0.0,
        lt=1.0,
    )

    @field_validator(
        "numeric_columns",
        "categorical_columns",
    )
    @classmethod
    def validate_feature_names(
        cls,
        value: list[str],
    ) -> list[str]:
        if any(not isinstance(name, str) or not name.strip() for name in value):
            raise ValueError("Feature column names must be nonempty strings.")

        if len(value) != len(set(value)):
            raise ValueError("Feature column names must be unique.")

        return value

    @model_validator(mode="after")
    def validate_feature_roles(self):
        numeric = set(self.numeric_columns)
        categorical = set(self.categorical_columns)

        if numeric & categorical:
            raise ValueError("Numeric and categorical columns must be disjoint.")

        if self.target_column in numeric | categorical:
            raise ValueError("Target column cannot also be a feature.")

        if not numeric and not categorical:
            raise ValueError("At least one feature column is required.")

        return self


class DatasetMLConfigurationResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID
    project_id: uuid.UUID
    dataset_version_id: uuid.UUID

    schema_version: str
    task_type: str

    target_column: str
    numeric_columns: list[str]
    categorical_columns: list[str]

    created_at: datetime


class PipelineVersionResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID
    project_id: uuid.UUID
    dataset_version_id: uuid.UUID

    schema_version: str
    specification: dict[str, Any]

    created_at: datetime


class EvaluationProtocolResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID
    project_id: uuid.UUID
    dataset_version_id: uuid.UUID

    schema_version: str
    validation_fraction: float

    created_at: datetime


class ResearchConfigurationCreateResponse(BaseModel):
    ml_configuration: DatasetMLConfigurationResponse
    pipeline_version: PipelineVersionResponse
    evaluation_protocol: EvaluationProtocolResponse


class ResearchConfigurationBundleResponse(BaseModel):
    ml_configuration: DatasetMLConfigurationResponse

    pipeline_versions: list[PipelineVersionResponse]

    evaluation_protocols: list[EvaluationProtocolResponse]
