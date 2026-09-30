import json
from copy import deepcopy
from math import isfinite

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
) -> dict:
    """Evaluate unique pipelines and rank successful results by macro F1."""
    if not pipelines:
        raise ValueError("A population must contain at least one pipeline.")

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
    for pipeline in unique:
        try:
            diagnostics = evaluate_with_diagnostics(
                pipeline,
                X,
                y,
                numeric_columns=numeric_columns,
                categorical_columns=categorical_columns,
                validation_fraction=validation_fraction,
                random_seed=random_seed,
                timeout_seconds=timeout_seconds,
            )
            metrics = diagnostics["metrics"]
            score = metrics["f1_macro"]
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("Invalid macro F1 returned by evaluation.")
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

    ranked.sort(key=lambda entry: entry["metrics"]["f1_macro"], reverse=True)
    return {"ranked": ranked, "failures": failures}
