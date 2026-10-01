import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from backend.evaluation.metrics import evaluate_classification
from backend.evaluation.test_partition import DevelopmentTestSplit
from backend.ml.data_validation import validate_classification_inputs
from backend.ml.prediction import predict_classification_pipeline
from backend.ml.training import train_classification_pipeline
from backend.ml.validation import validate_pipeline


def evaluate_final_classification_with_model(
    specification: dict,
    partition: DevelopmentTestSplit,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[dict, Pipeline]:
    """Fit a selected pipeline on development rows and score reserved test rows."""
    errors = validate_pipeline(specification)
    if errors:
        raise ValueError(f"Invalid selected pipeline: {errors}")

    for name, X, y in (
        ("development", partition.X_development, partition.y_development),
        ("test", partition.X_test, partition.y_test),
    ):
        errors = validate_classification_inputs(X, y)
        if errors:
            raise ValueError(f"Invalid {name} inputs: {errors}")
        if not X.index.is_unique:
            raise ValueError(f"{name} rows must have unique identifiers.")

    if not partition.X_development.index.intersection(
        partition.X_test.index
    ).empty:
        raise ValueError("Development and test row identifiers overlap.")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fitted = train_classification_pipeline(
            specification,
            partition.X_development,
            partition.y_development,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        )

    output = predict_classification_pipeline(fitted, partition.X_test)
    predictions = pd.Series(
        output["predictions"],
        index=partition.y_test.index,
        name="prediction",
    )
    metrics = evaluate_classification(partition.y_test, predictions)

    report = {
        "test_metrics": metrics,
        "development_rows": len(partition.y_development),
        "test_rows": len(partition.y_test),
        "converged": not any(
            issubclass(item.category, ConvergenceWarning) for item in caught
        ),
        "warnings": [
            {
                "category": item.category.__name__,
                "message": str(item.message)[:500],
            }
            for item in caught[:3]
        ],
    }
    return report, fitted


def evaluate_final_classification(
    specification: dict,
    partition: DevelopmentTestSplit,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict:
    """Return final metrics without exposing the fitted model."""
    report, _ = evaluate_final_classification_with_model(
        specification,
        partition,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    return report
