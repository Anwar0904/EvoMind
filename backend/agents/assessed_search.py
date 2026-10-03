from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import pandas as pd

from backend.agents.assessment_validation import validate_dataset_assessment
from backend.agents.assessment_memory import assess_with_memory
from backend.agents.data_scientist import assess_classification_dataset
from backend.ai.interfaces import LLMClient
from backend.evolution.search import run_population_search
from backend.memory.assessment_records import memory_record_hash
from backend.memory.storage import LocalMemoryStore


class AssessmentSearchBlocked(ValueError):
    """Raised when dataset assessment prevents this search."""

    def __init__(self, assessment: dict):
        self.assessment = deepcopy(assessment)
        super().__init__(
            f"Dataset assessment requires resolution: {assessment['status']}"
        )


def run_assessed_population_search(
    initial_parents: list[dict],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    offspring_per_parent: int,
    survivor_count: int,
    max_generations: int,
    timeout_seconds: float,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
    llm_client: LLMClient | None = None,
    objective: str = "Improve validation macro F1",
    crossover_per_pair: int = 0,
    max_evaluations: int | None = None,
    search_timeout_seconds: float | None = None,
    on_checkpoint: Callable[[dict], None] | None = None,
    resume_checkpoint: dict | None = None,
    assessment_store: LocalMemoryStore | None = None,
    dataset_version_id: str | None = None,
    evaluation_protocol_id: str | None = None,
    max_memory_records: int = 1000,
) -> dict:
    """Assess development inputs before starting population search."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")

    if type(max_memory_records) is not int or max_memory_records < 1:
        raise ValueError("max_memory_records must be a positive integer.")

    if assessment_store is None:
        if dataset_version_id is not None or evaluation_protocol_id is not None:
            raise ValueError("Memory metadata requires an assessment_store.")
    elif not isinstance(assessment_store, LocalMemoryStore):
        raise ValueError("assessment_store must be a LocalMemoryStore.")

    features = X.copy(deep=True)
    target = y.copy(deep=True)
    parents = deepcopy(initial_parents)

    memory_context = None
    if assessment_store is None:
        assessment = assess_classification_dataset(
            features,
            target,
            validation_fraction=validation_fraction,
            random_seed=random_seed,
        )
    else:
        memory = assess_with_memory(
            features,
            target,
            assessment_store,
            dataset_version_id=dataset_version_id,
            evaluation_protocol_id=evaluation_protocol_id,
            validation_fraction=validation_fraction,
            random_seed=random_seed,
            max_records=max_memory_records,
        )
        assessment = memory["assessment"]
        record = memory["assessment_record"]
        memory_context = {
            "memory_source": memory["memory_source"],
            "record_id": record["record_id"],
            "sha256": memory_record_hash(record),
            "retrieval": deepcopy(memory["retrieval"]),
        }
    validate_dataset_assessment(assessment)

    if assessment["status"] != "eligible_for_search":
        raise AssessmentSearchBlocked(assessment)

    if resume_checkpoint is not None and "assessment_reference" in resume_checkpoint:
        if memory_context is None:
            raise ValueError("Linked checkpoint requires memory-backed assessment.")
        expected_reference = {
            "record_id": memory_context["record_id"],
            "sha256": memory_context["sha256"],
        }
        if resume_checkpoint["assessment_reference"] != expected_reference:
            raise ValueError("Checkpoint assessment differs from the search gate.")

    recommendations = assessment["feature_recommendations"]
    result = run_population_search(
        parents,
        features,
        target,
        offspring_per_parent=offspring_per_parent,
        survivor_count=survivor_count,
        max_generations=max_generations,
        numeric_columns=list(recommendations["numeric_columns"]),
        categorical_columns=list(recommendations["categorical_columns"]),
        validation_fraction=validation_fraction,
        random_seed=random_seed,
        timeout_seconds=timeout_seconds,
        llm_client=llm_client,
        objective=objective,
        crossover_per_pair=crossover_per_pair,
        max_evaluations=max_evaluations,
        search_timeout_seconds=search_timeout_seconds,
        on_checkpoint=on_checkpoint,
        resume_checkpoint=deepcopy(resume_checkpoint),
        assessment_store=assessment_store,
    )

    response = {
        "assessment": deepcopy(assessment),
        "search_result": result,
    }
    if memory_context is not None:
        response["assessment_memory"] = deepcopy(memory_context)
    return response
