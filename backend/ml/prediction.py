import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from backend.ml.data_validation import validate_feature_columns


class PredictionInputError(ValueError):
    """Invalid prediction input, with structured error details."""

    def __init__(self, errors: list[dict[str, str]]):
        self.errors = errors
        details = "; ".join(
            f"{error['path']}: {error['message']}"
            for error in errors
        )
        super().__init__(details)


def predict_classification_pipeline(
    pipeline: Pipeline,
    X_new: pd.DataFrame,
) -> dict:
    """Return predictions using a fitted EvoMind classification pipeline."""
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Expected an EvoMind scikit-learn Pipeline.")

    required_steps = {"preprocessor", "classifier"}
    if not required_steps.issubset(pipeline.named_steps):
        raise ValueError("Pipeline is missing the required EvoMind steps.")

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    check_is_fitted(preprocessor)
    check_is_fitted(classifier)

    if not isinstance(X_new, pd.DataFrame):
        raise PredictionInputError([{
            "path": "X",
            "rule": "type",
            "message": "Prediction features must be a pandas DataFrame.",
        }])

    if X_new.empty:
        raise PredictionInputError([{
            "path": "X",
            "rule": "empty",
            "message": "Prediction data must contain rows and columns.",
        }])

    # Recover feature selections from the fitted preprocessing configuration.
    groups = {
        name: list(columns)
        for name, transformer, columns in preprocessor.transformers_
        if name in {"numeric", "categorical"}
    }
    numeric_columns = groups.get("numeric", [])
    categorical_columns = groups.get("categorical", [])

    errors = validate_feature_columns(
        X_new,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )

    # A prediction batch may have an entirely missing column.
    # Its replacement values were already learned during training.
    errors = [
        error for error in errors
        if error["rule"] != "empty_feature"
    ]

    if errors:
        raise PredictionInputError(errors)

    selected = numeric_columns + categorical_columns
    prepared = X_new.loc[:, selected].copy()

    for name in numeric_columns:
        prepared[name] = prepared[name].astype("float64")

    for name in categorical_columns:
        values = prepared[name].astype(object)
        prepared[name] = values.where(values.notna(), np.nan)

    predictions = pipeline.predict(prepared)
    probabilities = pipeline.predict_proba(prepared)

    return {
        "classes": classifier.classes_.tolist(),
        "predictions": predictions.tolist(),
        "probabilities": probabilities.tolist(),
    }