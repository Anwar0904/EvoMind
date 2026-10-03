from __future__ import annotations

import json
import math
from copy import deepcopy
from time import perf_counter

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.experiment_planner import validate_comparison_plan
from backend.experiments.worker import evaluate_with_diagnostics
from backend.memory.assessment_records import memory_record_hash
from backend.ml.fingerprints import fingerprint_classification_data


class InvalidEvaluationDiagnostics(ValueError):
    """Raised when a worker returns malformed diagnostic results."""


def _check_diagnostics(result: dict) -> dict:
    if not isinstance(result, dict):
        raise InvalidEvaluationDiagnostics("Worker diagnostics must be a dictionary.")
    metrics = result.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) != {"accuracy", "f1_macro"}:
        raise InvalidEvaluationDiagnostics("Worker metrics are missing or unexpected.")

    for value in metrics.values():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise InvalidEvaluationDiagnostics(
                "Worker metrics must be finite numbers between zero and one."
            )
    if type(result.get("converged")) is not bool:
        raise InvalidEvaluationDiagnostics("Worker convergence must be boolean.")
    warnings = result.get("warnings")
    if not isinstance(warnings, list) or any(
        not isinstance(warning, dict)
        or set(warning) != {"category", "message"}
        or not isinstance(warning["category"], str)
        or not warning["category"]
        or not isinstance(warning["message"], str)
        for warning in warnings
    ):
        raise InvalidEvaluationDiagnostics(
            "Worker warnings must contain category and message strings."
        )

    return {
        "metrics": deepcopy(metrics),
        "converged": result["converged"],
        "warnings": deepcopy(warnings),
    }


def _evaluate(
    specification: dict,
    X: pd.DataFrame,
    y: pd.Series,
    settings: dict,
    timeout_seconds: float,
) -> dict:
    started = perf_counter()
    try:
        diagnostics = evaluate_with_diagnostics(
            deepcopy(specification),
            X.copy(deep=True),
            y.copy(deep=True),
            numeric_columns=list(settings["numeric_columns"]),
            categorical_columns=list(settings["categorical_columns"]),
            validation_fraction=settings["validation_fraction"],
            random_seed=settings["random_seed"],
            timeout_seconds=timeout_seconds,
        )
        checked = _check_diagnostics(diagnostics)
    except Exception as exc:
        if isinstance(exc, TimeoutError):
            code = "TIMEOUT_EXCEEDED"
        elif isinstance(exc, InvalidEvaluationDiagnostics):
            code = "INVALID_DIAGNOSTICS"
        else:
            code = "EXECUTION_FAILED"
        return {
            "status": "failed",
            "metrics": None,
            "converged": None,
            "warnings": [],
            "error": {
                "code": code,
                "exception_type": type(exc).__name__,
            },
            "duration_seconds": perf_counter() - started,
        }

    return {
        "status": "completed",
        **checked,
        "error": None,
        "duration_seconds": perf_counter() - started,
    }


def execute_comparison_plan(
    plan: dict,
    research: dict,
    assessment: dict,
    reference_pipeline: dict,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:
    """Run each planned pair sequentially with timed diagnostic workers."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")

    plan = deepcopy(plan)
    research = deepcopy(research)
    assessment = deepcopy(assessment)
    reference_pipeline = deepcopy(reference_pipeline)
    features = X.copy(deep=True)
    target = y.copy(deep=True)

    validate_comparison_plan(plan, research, assessment, reference_pipeline)
    settings = plan["settings"]
    measured_assessment = assess_classification_dataset(
        features,
        target,
        validation_fraction=settings["validation_fraction"],
        random_seed=settings["random_seed"],
    )
    if memory_record_hash(measured_assessment) != plan["assessment_sha256"]:
        raise ValueError("Live development assessment differs from the plan.")

    # The fingerprint records actual execution inputs. A plan's assessment
    # hash alone does not establish the identity of earlier raw input rows.
    fingerprint = fingerprint_classification_data(features, target)
    started = perf_counter()
    comparisons = []
    completed_evaluations = 0
    failed_evaluations = 0

    for comparison in plan["comparisons"]:
        evaluations = {}
        for role in ("baseline", "candidate"):
            evaluation = _evaluate(
                comparison[role],
                features,
                target,
                settings,
                plan["timeout_seconds"],
            )
            evaluations[role] = evaluation
            if evaluation["status"] == "completed":
                completed_evaluations += 1
            else:
                failed_evaluations += 1

        baseline = evaluations["baseline"]
        candidate = evaluations["candidate"]
        both_completed = (
            baseline["status"] == "completed"
            and candidate["status"] == "completed"
        )
        both_converged = (
            both_completed
            and baseline["converged"]
            and candidate["converged"]
        )
        if not both_completed:
            status = "incomplete"
        elif not both_converged:
            status = "not_converged"
        else:
            status = "completed"

        comparisons.append({
            "hypothesis_id": comparison["hypothesis_id"],
            "comparison": comparison["comparison"],
            "status": status,
            **evaluations,
            "f1_macro_delta": (
                candidate["metrics"]["f1_macro"] - baseline["metrics"]["f1_macro"]
                if both_completed else None
            ),
        })

    result = {
        "schema_version": "1.0",
        "agent": "ml_engineer",
        "plan_sha256": memory_record_hash(plan),
        "development_fingerprint": deepcopy(fingerprint),
        "primary_metric": plan["primary_metric"],
        "settings": deepcopy(settings),
        "attempted_evaluations": completed_evaluations + failed_evaluations,
        "completed_evaluations": completed_evaluations,
        "failed_evaluations": failed_evaluations,
        "comparisons": comparisons,
        "duration_seconds": perf_counter() - started,
        "limitations": [
            "Results use one development holdout and one seed.",
            "Validation differences do not establish statistical significance.",
            "Non-converged fits require review before interpreting differences.",
            "Research narrative accuracy is not certified by execution.",
        ],
    }
    json.dumps(result, allow_nan=False)
    return result
