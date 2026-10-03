from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import pandas as pd

from backend.agents.assessment_validation import validate_dataset_assessment
from backend.agents.data_scientist import assess_classification_dataset
from backend.ai.interfaces import LLMClient
from backend.evolution.search import run_population_search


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
) -> dict:
    """Assess development inputs before starting population search."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")

    features = X.copy(deep=True)
    target = y.copy(deep=True)
    parents = deepcopy(initial_parents)

    assessment = assess_classification_dataset(
        features,
        target,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
    )
    validate_dataset_assessment(assessment)

    if assessment["status"] != "eligible_for_search":
        raise AssessmentSearchBlocked(assessment)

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
    )

    return {
        "assessment": deepcopy(assessment),
        "search_result": result,
    }
