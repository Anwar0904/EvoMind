from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from backend.core.validation import validate_experiment_request


@dataclass
class DatasetInputs:
    version_id: str
    X: pd.DataFrame
    y: pd.Series
    numeric_columns: list[str]
    categorical_columns: list[str]


@dataclass
class PipelineConfig:
    version_id: str
    specification: dict


@dataclass
class EvaluationConfig:
    version_id: str
    validation_fraction: float


class ExperimentResolver(Protocol):
    """Supply the versioned inputs named by an experiment request."""

    def get_dataset(self, version_id: str) -> DatasetInputs:
        ...

    def get_pipeline(self, version_id: str) -> PipelineConfig:
        ...

    def get_evaluation(self, version_id: str) -> EvaluationConfig:
        ...


def resolve_experiment_request(
    request: dict,
    resolver: ExperimentResolver,
) -> tuple[DatasetInputs, PipelineConfig, EvaluationConfig]:
    """Resolve the three referenced versions and verify their IDs."""
    errors = validate_experiment_request(request)
    if errors:
        raise ValueError(f"Invalid experiment request: {errors}")

    dataset = resolver.get_dataset(request["dataset_version_id"])
    pipeline = resolver.get_pipeline(request["pipeline_version_id"])
    evaluation = resolver.get_evaluation(request["evaluation_protocol_id"])

    for name, actual, expected in (
        ("dataset", dataset.version_id, request["dataset_version_id"]),
        ("pipeline", pipeline.version_id, request["pipeline_version_id"]),
        (
            "evaluation",
            evaluation.version_id,
            request["evaluation_protocol_id"],
        ),
    ):
        if actual != expected:
            raise ValueError(f"Resolved {name} version does not match request.")

    return dataset, pipeline, evaluation
