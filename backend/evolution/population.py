from backend.ml.selection_metrics import resolve_metric
import json
from copy import deepcopy
from math import isfinite
from time import perf_counter

import pandas as pd

from backend.experiments.worker import evaluate_with_diagnostics
from backend.ml.validation import validate_pipeline


def evaluate_population(
    pipelines: list[dict],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float,
    random_seed: int,
    timeout_seconds: float,
    deadline_at: float | None = None,
    selection_metric: str = "f1_macro",
) -> dict:
    """Evaluate unique pipelines and rank successful results by the selected metric."""
    selection_metric = resolve_metric("classification", selection_metric)
    if not pipelines:
        raise ValueError("A population must contain at least one pipeline.")

    if deadline_at is not None:
        if (
            isinstance(deadline_at, bool)
            or not isinstance(deadline_at, (int, float))
            or not isfinite(deadline_at)
        ):
            raise ValueError("deadline_at must be a finite number.")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite.")

    unique = []
    seen = set()
    for index, pipeline in enumerate(pipelines):
        if validate_pipeline(pipeline):
            raise ValueError(f"Population pipeline {index} is invalid.")
        key = json.dumps(pipeline, sort_keys=True, allow_nan=False)
        if key not in seen:
            seen.add(key)
            unique.append(deepcopy(pipeline))

    ranked = []
    failures = []
    attempted = 0
    for pipeline in unique:
        worker_timeout = timeout_seconds
        if deadline_at is not None:
            remaining = deadline_at - perf_counter()
            if remaining <= 0:
                break
            worker_timeout = min(timeout_seconds, remaining)

        attempted += 1
        try:
            diagnostics = evaluate_with_diagnostics(
                pipeline,
                X,
                y,
                numeric_columns=numeric_columns,
                categorical_columns=categorical_columns,
                validation_fraction=validation_fraction,
                random_seed=random_seed,
                timeout_seconds=worker_timeout,
            )
            metrics = diagnostics["metrics"]
            score = metrics[selection_metric]
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("Invalid selection metric returned by evaluation.")
        except (TimeoutError, RuntimeError, ValueError, KeyError) as exc:
            failures.append({
                "pipeline": pipeline,
                "error": str(exc),
            })
            continue

        ranked.append({
            "pipeline": pipeline,
            "metrics": metrics,
            "converged": diagnostics.get(
                "converged",
                not any(
                    item["category"] == "ConvergenceWarning"
                    for item in diagnostics.get("warnings", [])
                ),
            ),
            "warnings": diagnostics.get("warnings", []),
        })

    ranked.sort(key=lambda entry: entry["metrics"][selection_metric], reverse=True)
    result = {"ranked": ranked, "failures": failures}
    if deadline_at is not None:
        result["attempted_evaluations"] = attempted
        result["unevaluated_count"] = len(unique) - attempted
        result["deadline_exhausted"] = perf_counter() >= deadline_at
    return result
