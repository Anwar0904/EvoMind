from backend.ml.selection_metrics import resolve_metric
from copy import deepcopy
from itertools import product
from math import isfinite
import random
from time import perf_counter

import pandas as pd

from backend.agents import comparison_execution as execution
from backend.agents.data_scientist import assess_classification_dataset
from backend.ml.builder import build_pipeline
from backend.ml.fingerprints import fingerprint_classification_data
from backend.evolution.classification_families import EXTRA_GRIDS
from backend.ml.validation import validate_pipeline


def _choices(values, original):
    return values if original in values else values + (original,)


def random_search_candidates(reference: dict, *, random_seed: int) -> list[dict]:
    """Shuffle the mutation grid without replacement, keeping the reference first."""
    if type(random_seed) is not int or not 0 <= random_seed <= 4294967295:
        raise ValueError("Sampling seed must be an unsigned 32-bit integer.")
    if validate_pipeline(reference):
        raise ValueError("Invalid reference pipeline.")
    reference = deepcopy(reference)
    family = reference["model"]["name"]
    candidates = []
    if family == "logistic_regression":
        parameters = reference["model"]["hyperparameters"]
        grid = product(
            _choices(("standard", "none"),
                     reference["preprocessing"]["numeric"]["scaler"]),
            _choices((0.01, 0.1, 1.0, 10.0, 100.0), parameters["C"]),
            _choices((None, "balanced"), parameters["class_weight"]),
        )
        for scaler, strength, weight in grid:
            candidate = deepcopy(reference)
            candidate["preprocessing"]["numeric"]["scaler"] = scaler
            parameters = candidate["model"]["hyperparameters"]
            parameters["C"] = strength
            parameters["class_weight"] = weight
            candidates.append(candidate)
    elif family == "random_forest":
        parameters = reference["model"]["hyperparameters"]
        grid = product(
            _choices(("standard", "none"),
                     reference["preprocessing"]["numeric"]["scaler"]),
            _choices((50, 100, 200), parameters["n_estimators"]),
            _choices((None, 4, 8, 16), parameters["max_depth"]),
            _choices((1, 2, 4), parameters["min_samples_leaf"]),
            _choices(("sqrt", "log2", None), parameters["max_features"]),
            _choices((None, "balanced", "balanced_subsample"),
                     parameters["class_weight"]),
        )
        for scaler, trees, depth, leaf, features, weight in grid:
            candidate = deepcopy(reference)
            candidate["preprocessing"]["numeric"]["scaler"] = scaler
            parameters = candidate["model"]["hyperparameters"]
            parameters.update(
                n_estimators=trees, max_depth=depth,
                min_samples_leaf=leaf, max_features=features,
                class_weight=weight,
            )
            candidates.append(candidate)
    elif family in EXTRA_GRIDS:
        axes = EXTRA_GRIDS[family]
        for scaler, *values in product(("standard", "none"), *axes.values()):
            candidate = deepcopy(reference)
            candidate["preprocessing"]["numeric"]["scaler"] = scaler
            candidate["model"]["hyperparameters"] = dict(zip(axes, values))
            candidates.append(candidate)
    else:
        raise ValueError("Unsupported model family.")

    reference_key = execution.memory_record_hash(reference)
    candidates = [
        candidate for candidate in candidates
        if execution.memory_record_hash(candidate) != reference_key
    ]
    random.Random(random_seed).shuffle(candidates)
    return [reference] + candidates


def run_random_search(
    reference: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    max_evaluations: int,
    sampling_seed: int = 42,
    random_seed: int = 42,
    validation_fraction: float = 0.2,
    timeout_seconds: float = 30,
    search_timeout_seconds: float = 120,
    search_space: dict | None = None,
    selection_metric: str = "f1_macro",
) -> dict:
    """Run a bounded, reproducible baseline over one fixed model-family grid."""
    selection_metric = resolve_metric("classification", selection_metric)
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= 1000:
        raise ValueError("max_evaluations must be an integer from 1 to 1000.")
    if type(random_seed) is not int or not 0 <= random_seed <= 4294967295:
        raise ValueError("Split seed must be an unsigned 32-bit integer.")
    for value in (timeout_seconds, search_timeout_seconds):
        if (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value <= 0
        ):
            raise ValueError("Timeouts must be positive finite numbers.")
    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not isfinite(validation_fraction)
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be between zero and one.")

    reference = deepcopy(reference)
    features = X.copy(deep=True)
    target = y.copy(deep=True)
    build_pipeline(
        reference, numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    columns = list(numeric_columns) + list(categorical_columns)
    if any(column not in features.columns for column in columns):
        raise ValueError("Selected feature columns are missing.")
    assessment = assess_classification_dataset(
        features, target,
        validation_fraction=validation_fraction, random_seed=random_seed,
    )
    if assessment["status"] != "eligible_for_search":
        raise ValueError("Development assessment requires review.")
    space_description = None
    if search_space is None:
        candidates = random_search_candidates(reference, random_seed=sampling_seed)
    else:
        from backend.evolution.search_space import (
            describe_classification_search_space,
            sample_classification_search_space,
        )
        candidates = sample_classification_search_space(
            search_space, random_seed=sampling_seed,
        )
        if candidates[0] != reference:
            raise ValueError("Reference differs from the declared search space.")
        space_description = describe_classification_search_space(search_space)
    settings = {
        "numeric_columns": list(numeric_columns),
        "categorical_columns": list(categorical_columns),
        "validation_fraction": validation_fraction,
        "random_seed": random_seed,
    }
    fingerprint = fingerprint_classification_data(features, target)
    started = perf_counter()
    deadline = started + search_timeout_seconds
    evaluations = []
    stop_reason = "search_space_exhausted"

    for candidate in candidates:
        if len(evaluations) >= max_evaluations:
            stop_reason = "max_evaluations"
            break
        remaining = deadline - perf_counter()
        if remaining <= 0:
            stop_reason = "search_timeout"
            break
        evaluation = execution._evaluate(
            candidate, features, target, settings,
            min(timeout_seconds, remaining),
        )
        evaluations.append({
            "pipeline": deepcopy(candidate),
            "pipeline_sha256": execution.memory_record_hash(candidate),
            **evaluation,
        })
    if len(evaluations) >= max_evaluations:
        stop_reason = "max_evaluations"

    ranked = sorted(
        [
            deepcopy(entry) for entry in evaluations
            if entry["status"] == "completed" and entry["converged"]
        ],
        key=lambda entry: entry["metrics"][selection_metric],
        reverse=True,
    )
    return {
        "schema_version": "1.0",
        "strategy": "random_search",
        **({} if selection_metric == "f1_macro" else {"selection_metric": selection_metric}),
        "model_family": (
            reference["model"]["name"] if search_space is None else "mixed"
        ),
        **(
            {} if space_description is None
            else {"search_space": deepcopy(space_description)}
        ),
        "sampling_seed": sampling_seed,
        "settings": deepcopy(settings),
        "reference_pipeline": deepcopy(reference),
        "development_fingerprint": fingerprint,
        "max_evaluations": max_evaluations,
        "timeout_seconds": timeout_seconds,
        "search_timeout_seconds": search_timeout_seconds,
        "total_evaluations": len(evaluations),
        "completed_evaluations": sum(
            entry["status"] == "completed" for entry in evaluations
        ),
        "failed_evaluations": sum(
            entry["status"] == "failed" for entry in evaluations
        ),
        "evaluations": evaluations,
        "ranked": ranked,
        "best_pipeline": deepcopy(ranked[0]["pipeline"]) if ranked else None,
        "best_metrics": deepcopy(ranked[0]["metrics"]) if ranked else None,
        "stop_reason": stop_reason,
        "duration_seconds": perf_counter() - started,
        "promotion_allowed": False,
        "limitations": [
            (
                "The reference is evaluated first; later grid candidates are shuffled."
                if search_space is None else
                "Both family references are evaluated first; remaining candidates are shuffled."
            ),
            (
                "Search uses one model family, one development holdout, and one seed."
                if search_space is None else
                "Search uses two model families, one development holdout, and one seed."
            ),
            "Logistic max_iter and random forest random_state remain fixed.",
            "Wall-time limits can reduce the number of attempted evaluations.",
            "Validation selection does not establish generalization.",
        ],
    }
