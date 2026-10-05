from __future__ import annotations

import pandas as pd

from backend.data.schema.detector import detect_schema
from backend.ml.data_validation import validate_feature_columns


def recommend_classification_features(X: pd.DataFrame) -> dict:
    """Recommend supported features using development data only."""
    schema = detect_schema(X)
    numeric = []
    categorical = []
    excluded = []

    def exclude(name: str, reason: str, errors: list | None = None) -> None:
        excluded.append({
            "name": name,
            "reason": reason,
            "errors": errors if errors is not None else [],
        })

    for name in X.columns:
        if name in schema["unsupported_columns"]:
            exclude(name, "unsupported_values")
            continue
        if name in schema["boolean_columns"]:
            exclude(name, "boolean_conversion_required")
            continue
        if name in schema["datetime_columns"]:
            exclude(name, "datetime_feature_engineering_required")
            continue

        is_numeric = name in schema["numeric_columns"]
        errors = validate_feature_columns(
            X,
            numeric_columns=[name] if is_numeric else [],
            categorical_columns=[] if is_numeric else [name],
        )
        if errors:
            exclude(name, "training_validation_failed", errors)
            continue

        if X[name].nunique(dropna=True) == 1:
            exclude(name, "constant_observed_values")
            continue

        if is_numeric:
            numeric.append(name)
        else:
            categorical.append(name)

    validation_errors = validate_feature_columns(
        X,
        numeric_columns=numeric,
        categorical_columns=categorical,
    )

    return {
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "excluded_columns": excluded,
        "ready_for_feature_validation": not validation_errors,
        "validation_errors": validation_errors,
    }
