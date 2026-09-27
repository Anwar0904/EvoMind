import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from backend.ml.builder import build_pipeline
from backend.ml.data_validation import (
    validate_classification_inputs,
    validate_feature_columns,
)


class TrainingInputError(ValueError):
    """Invalid training input, with structured error details."""

    def __init__(self, errors: list[dict[str, str]]):
        self.errors = errors
        details = "; ".join(
            f"{error['path']}: {error['message']}"
            for error in errors
        )
        super().__init__(details)


def train_classification_pipeline(
    specification: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    """Validate training inputs and return a fitted pipeline."""
    errors = validate_classification_inputs(X_train, y_train)
    if errors:
        raise TrainingInputError(errors)

    errors = validate_feature_columns(
        X_train,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    if errors:
        raise TrainingInputError(errors)

    pipeline = build_pipeline(
        specification,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )

    # Work on selected copies so the caller's data remains unchanged.
    selected = numeric_columns + categorical_columns
    prepared = X_train.loc[:, selected].copy()

    # Normalize supported missing-value representations for the imputers.
    for name in numeric_columns:
        prepared[name] = prepared[name].astype("float64")

    for name in categorical_columns:
        values = prepared[name].astype(object)
        prepared[name] = values.where(values.notna(), np.nan)

    pipeline.fit(prepared, y_train.copy())
    return pipeline