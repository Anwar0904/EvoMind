from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

from backend.agents.research import validate_research_hypotheses
from backend.memory.assessment_records import memory_record_hash
from backend.ml.validation import validate_pipeline


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "comparison-plan.v1.schema.json"
)


class AssessmentPlanningBlocked(ValueError):
    """Raised when the assessment prevents executable comparison planning."""

    def __init__(self, assessment: dict):
        self.assessment = deepcopy(assessment)
        super().__init__(
            f"Comparison planning requires resolution: {assessment['status']}"
        )


def _validate_structure(plan: dict) -> None:
    try:
        json.dumps(plan, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Comparison plan must contain finite JSON.") from exc

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    error = next(Draft202012Validator(schema).iter_errors(plan), None)
    if error is not None:
        raise ValueError(f"Invalid comparison plan: {error.message}")

    if type(plan["max_evaluations"]) is not int:
        raise ValueError("max_evaluations must be an integer.")
    if type(plan["planned_evaluations"]) is not int:
        raise ValueError("planned_evaluations must be an integer.")
    if isinstance(plan["timeout_seconds"], bool):
        raise ValueError("timeout_seconds must be positive and finite.")


def _construct_plan(
    research: dict,
    assessment: dict,
    reference_pipeline: dict,
    *,
    max_evaluations: int,
    timeout_seconds: float,
) -> dict:
    if type(max_evaluations) is not int or not 2 <= max_evaluations <= 6:
        raise ValueError("max_evaluations must be an integer from 2 to 6.")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be positive and finite.")

    research = deepcopy(research)
    assessment = deepcopy(assessment)
    reference_pipeline = deepcopy(reference_pipeline)
    validate_research_hypotheses(research, assessment)

    if assessment["status"] != "eligible_for_search":
        raise AssessmentPlanningBlocked(assessment)

    errors = validate_pipeline(reference_pipeline)
    if errors:
        raise ValueError(f"Invalid reference pipeline: {errors}")

    planned_evaluations = 2 * len(research["hypotheses"])
    if planned_evaluations > max_evaluations:
        raise ValueError("The complete comparison plan exceeds max_evaluations.")

    recommendations = assessment["feature_recommendations"]
    split = assessment["split_check"]
    settings = {
        "numeric_columns": list(recommendations["numeric_columns"]),
        "categorical_columns": list(recommendations["categorical_columns"]),
        "validation_fraction": split["validation_fraction"],
        "random_seed": split["random_seed"],
    }

    comparisons = []
    for hypothesis in research["hypotheses"]:
        baseline = deepcopy(reference_pipeline)
        candidate = deepcopy(reference_pipeline)
        comparison = hypothesis["comparison"]

        if (
            reference_pipeline["model"]["name"] == "random_forest"
            and comparison != "class_weight_none_vs_balanced"
        ):
            weight = reference_pipeline["model"]["hyperparameters"]["class_weight"]
            # balanced_subsample has no logistic regression counterpart.
            shared_weight = None if weight == "balanced_subsample" else weight
            baseline["model"] = {
                "name": "logistic_regression",
                "hyperparameters": {
                    "C": 1.0,
                    "max_iter": 500,
                    "class_weight": shared_weight,
                },
            }
            if comparison == "standard_scaling_vs_no_scaling":
                candidate = deepcopy(baseline)
            else:
                candidate["model"]["hyperparameters"]["class_weight"] = shared_weight

        if comparison == "standard_scaling_vs_no_scaling":
            baseline["preprocessing"]["numeric"]["scaler"] = "none"
            candidate["preprocessing"]["numeric"]["scaler"] = "standard"

        elif comparison == "class_weight_none_vs_balanced":
            baseline["model"]["hyperparameters"]["class_weight"] = None
            candidate["model"]["hyperparameters"]["class_weight"] = "balanced"

        elif comparison == "logistic_regression_vs_random_forest":
            if reference_pipeline["model"]["name"] == "logistic_regression":
                candidate["model"] = {
                    "name": "random_forest",
                    "hyperparameters": {
                        "n_estimators": 100,
                        "max_depth": None,
                        "min_samples_leaf": 1,
                        "max_features": "sqrt",
                        "class_weight": baseline["model"]["hyperparameters"][
                            "class_weight"
                        ],
                        "random_state": settings["random_seed"],
                    },
                }
        else:
            raise ValueError("Unsupported comparison.")

        for specification in (baseline, candidate):
            errors = validate_pipeline(specification)
            if errors:
                raise ValueError(f"Invalid planned pipeline: {errors}")

        comparisons.append({
            "hypothesis_id": hypothesis["hypothesis_id"],
            "comparison": comparison,
            "baseline": baseline,
            "candidate": candidate,
        })

    return {
        "schema_version": "1.0",
        "agent": "experiment_planner",
        "objective": research["objective"],
        "primary_metric": "f1_macro",
        "assessment_sha256": memory_record_hash(assessment),
        "research_sha256": memory_record_hash(research),
        "reference_pipeline_sha256": memory_record_hash(reference_pipeline),
        "settings": settings,
        "max_evaluations": max_evaluations,
        "timeout_seconds": timeout_seconds,
        "planned_evaluations": planned_evaluations,
        "comparisons": comparisons,
    }


def plan_research_comparisons(
    research: dict,
    assessment: dict,
    reference_pipeline: dict,
    *,
    max_evaluations: int = 6,
    timeout_seconds: float = 30,
) -> dict:
    """Construct controlled pipeline pairs without fitting models."""
    plan = _construct_plan(
        research,
        assessment,
        reference_pipeline,
        max_evaluations=max_evaluations,
        timeout_seconds=timeout_seconds,
    )
    _validate_structure(plan)
    return plan


def validate_comparison_plan(
    plan: dict,
    research: dict,
    assessment: dict,
    reference_pipeline: dict,
) -> None:
    """Check source hashes, settings, budget, and exact comparison variants."""
    snapshot = deepcopy(plan)
    _validate_structure(snapshot)
    expected = _construct_plan(
        research,
        assessment,
        reference_pipeline,
        max_evaluations=snapshot["max_evaluations"],
        timeout_seconds=snapshot["timeout_seconds"],
    )
    if memory_record_hash(snapshot) != memory_record_hash(expected):
        raise ValueError("Comparison plan does not match its sources and controls.")
