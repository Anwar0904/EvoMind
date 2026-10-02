from __future__ import annotations

import math

import pandas as pd

from backend.agents.assessment_validation import validate_dataset_assessment
from backend.data.profiling.profile import profile_classification_dataset
from backend.data.schema.recommendations import recommend_classification_features
from backend.evaluation.splitting import split_classification_data
from backend.ml.data_validation import validate_feature_columns


def assess_classification_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
) -> dict:
    """Assess development data without training or modifying it."""

    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not math.isfinite(validation_fraction)
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be between 0 and 1.")

    if type(random_seed) is not int or not 0 <= random_seed < 2**32:
        raise ValueError("random_seed must be an integer from 0 to 2**32 - 1.")

    profile = profile_classification_dataset(X, y)
    recommendations = recommend_classification_features(X)
    blockers = []

    for finding in profile["risks"]["findings"]:
        if finding["rule"] == "exact_target_copy":
            blockers.append({
                "rule": "exact_target_copy",
                "columns": list(finding["columns"]),
                "message": "Resolve target-copy provenance before search.",
            })

    if recommendations["validation_errors"]:
        blockers.append({
            "rule": "no_valid_feature_selection",
            "columns": [],
            "message": "No supported feature selection passed validation.",
        })

    split_report = {
        "validation_fraction": validation_fraction,
        "random_seed": random_seed,
        "feasible": False,
        "training_rows": None,
        "validation_rows": None,
        "training_feature_errors": [],
        "error": None,
    }

    try:
        partition = split_classification_data(
            X,
            y,
            validation_fraction=validation_fraction,
            random_seed=random_seed,
        )
    except ValueError as exc:
        split_report["error"] = str(exc)
        blockers.append({
            "rule": "holdout_split_failed",
            "columns": [],
            "message": str(exc),
        })
    else:
        split_report["feasible"] = True
        split_report["training_rows"] = len(partition.y_train)
        split_report["validation_rows"] = len(partition.y_validation)

        if not recommendations["validation_errors"]:
            errors = validate_feature_columns(
                partition.X_train,
                numeric_columns=recommendations["numeric_columns"],
                categorical_columns=recommendations["categorical_columns"],
            )
            split_report["training_feature_errors"] = errors
            if errors:
                blockers.append({
                    "rule": "training_features_invalid",
                    "columns": (
                        recommendations["numeric_columns"]
                        + recommendations["categorical_columns"]
                    ),
                    "message": "Recommended features failed validation "
                    "on the training partition.",
                })

    if blockers:
        status = "blocked"
    elif profile["risks"]["review_required"]:
        status = "review_required"
    else:
        status = "eligible_for_search"

    report = {
        "schema_version": "1.0",
        "assessment_mode": "deterministic",
        "status": status,
        "technical_checks_passed": not blockers,
        "profile": profile,
        "feature_recommendations": recommendations,
        "split_check": split_report,
        "blockers": blockers,
        "leakage_assessment": "not_certified",
    }

    validate_dataset_assessment(report)
    return report
