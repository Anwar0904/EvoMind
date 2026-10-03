from __future__ import annotations

from copy import deepcopy
from math import isfinite

import pandas as pd

from backend.agents.assessment_memory import assess_with_memory
from backend.agents.critic import (
    critique_comparison_record,
    validate_comparison_critique,
)
from backend.agents.comparison_execution import execute_comparison_plan
from backend.agents.experiment_planner import (
    AssessmentPlanningBlocked,
    plan_research_comparisons,
)
from backend.agents.research import propose_research_hypotheses
from backend.ai.interfaces import LLMClient
from backend.memory.comparison_records import (
    build_comparison_record,
    load_comparison_record,
    save_comparison_record,
    verify_comparison_record,
)
from backend.memory.storage import LocalMemoryStore
from backend.memory.assessment_records import memory_record_hash
from backend.ml.validation import validate_pipeline


def run_comparison_supervisor(
    X: pd.DataFrame,
    y: pd.Series,
    reference_pipeline: dict,
    client: LLMClient,
    *,
    assessment_store: LocalMemoryStore,
    comparison_store: LocalMemoryStore,
    dataset_version_id: str,
    evaluation_protocol_id: str,
    objective: str = "Improve validation macro F1",
    validation_fraction: float = 0.2,
    random_seed: int = 42,
    max_records: int = 1000,
    max_evaluations: int = 6,
    max_hypotheses: int = 3,
    timeout_seconds: float = 30,
    research_timeout_seconds: float | None = None,
    minimum_absolute_delta: float = 0.01,
) -> dict:
    """Run one assessment-to-review cycle with verified local persistence."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")
    if not all(
        isinstance(store, LocalMemoryStore)
        for store in (assessment_store, comparison_store)
    ):
        raise ValueError("Assessment and comparison stores are required.")
    for value in (dataset_version_id, evaluation_protocol_id):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Nonempty dataset and evaluation identifiers are required.")
    if (
        not isinstance(objective, str)
        or not objective.strip()
        or len(objective) > 500
    ):
        raise ValueError("Objective must contain 1 to 500 characters.")
    if not callable(getattr(client, "generate", None)):
        raise ValueError("An LLM client with a generate method is required.")
    if type(max_evaluations) is not int or not 2 <= max_evaluations <= 6:
        raise ValueError("max_evaluations must be an integer from 2 to 6.")
    if type(max_hypotheses) is not int or not 1 <= max_hypotheses <= 3:
        raise ValueError("max_hypotheses must be an integer from 1 to 3.")
    if type(max_records) is not int or max_records < 1:
        raise ValueError("max_records must be a positive integer.")
    if type(random_seed) is not int or not 0 <= random_seed <= 4294967295:
        raise ValueError("random_seed must be an unsigned 32-bit integer.")
    for name, value in (
        ("validation_fraction", validation_fraction),
        ("timeout_seconds", timeout_seconds),
        ("minimum_absolute_delta", minimum_absolute_delta),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one.")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")
    if not 0 <= minimum_absolute_delta <= 1:
        raise ValueError("minimum_absolute_delta must be between zero and one.")
    if research_timeout_seconds is not None and (
        isinstance(research_timeout_seconds, bool)
        or not isinstance(research_timeout_seconds, (int, float))
        or not isfinite(research_timeout_seconds)
        or research_timeout_seconds <= 0
    ):
        raise ValueError("research_timeout_seconds must be positive and finite.")

    features = X.copy(deep=True)
    target = y.copy(deep=True)
    reference = deepcopy(reference_pipeline)
    errors = validate_pipeline(reference)
    if errors:
        raise ValueError(f"Invalid reference pipeline: {errors}")
    if reference["model"]["name"] != "logistic_regression":
        raise ValueError("Comparison planning requires a logistic regression reference.")

    memory = assess_with_memory(
        features.copy(deep=True),
        target.copy(deep=True),
        assessment_store,
        dataset_version_id=dataset_version_id,
        evaluation_protocol_id=evaluation_protocol_id,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
        max_records=max_records,
    )
    assessment = deepcopy(memory["assessment"])
    if assessment["status"] != "eligible_for_search":
        raise AssessmentPlanningBlocked(assessment)

    proposal = propose_research_hypotheses(
        client,
        deepcopy(assessment),
        objective=objective,
        timeout_seconds=research_timeout_seconds,
        max_hypotheses=min(max_hypotheses, max_evaluations // 2),
    )
    research = deepcopy(proposal["research"])
    plan = plan_research_comparisons(
        deepcopy(research),
        deepcopy(assessment),
        deepcopy(reference),
        max_evaluations=max_evaluations,
        timeout_seconds=timeout_seconds,
    )
    result = execute_comparison_plan(
        deepcopy(plan),
        deepcopy(research),
        deepcopy(assessment),
        deepcopy(reference),
        features.copy(deep=True),
        target.copy(deep=True),
    )
    record = build_comparison_record(
        deepcopy(result),
        deepcopy(plan),
        deepcopy(research),
        deepcopy(assessment),
        deepcopy(reference),
        features.copy(deep=True),
        target.copy(deep=True),
        dataset_version_id=dataset_version_id,
        evaluation_protocol_id=evaluation_protocol_id,
    )
    saved_path = save_comparison_record(deepcopy(record), comparison_store)
    persisted = load_comparison_record(record["record_id"], comparison_store)
    if memory_record_hash(persisted) != memory_record_hash(record):
        raise ValueError("Saved comparison changed during readback.")
    verify_comparison_record(
        persisted, features.copy(deep=True), target.copy(deep=True)
    )
    review = critique_comparison_record(
        deepcopy(persisted),
        minimum_absolute_delta=minimum_absolute_delta,
    )
    validate_comparison_critique(review, persisted)

    return {
        "status": "review_required",
        "assessment_memory": deepcopy(memory),
        "research": deepcopy(research),
        "plan": deepcopy(plan),
        "comparison_record": deepcopy(persisted),
        "critic_review": deepcopy(review),
        "saved_comparison_path": str(saved_path),
        "promotion_allowed": False,
    }
