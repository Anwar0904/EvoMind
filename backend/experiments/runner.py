import pandas as pd

from backend.evaluation.metrics import evaluate_classification
from backend.evaluation.splitting import (
    ClassificationSplit,
    split_classification_data,
)
from backend.ml.prediction import predict_classification_pipeline
from backend.ml.training import train_classification_pipeline
from backend.ml.validation import validate_pipeline


def evaluate_classification_candidate(
    specification: dict,
    split: ClassificationSplit,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, float]:
    """Train one candidate and score it on the supplied validation split."""
    errors = validate_pipeline(specification)
    if errors:
        raise ValueError(f"Invalid pipeline specification: {errors}")

    pipeline = train_classification_pipeline(
        specification,
        split.X_train,
        split.y_train,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    result = predict_classification_pipeline(
        pipeline,
        split.X_validation,
    )
    predictions = pd.Series(
        result["predictions"],
        index=split.y_validation.index,
        name="prediction",
    )
    return evaluate_classification(split.y_validation, predictions)


def compare_classification_candidates(
    baseline: dict,
    candidate: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float = 0.2,
    random_seed: int = 42,
) -> dict:
    """Compare two valid pipelines on one reproducible holdout split."""
    for name, specification in (
        ("baseline", baseline),
        ("candidate", candidate),
    ):
        errors = validate_pipeline(specification)
        if errors:
            raise ValueError(f"Invalid {name} pipeline: {errors}")

    split = split_classification_data(
        X,
        y,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
    )
    baseline_metrics = evaluate_classification_candidate(
        baseline,
        split,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    candidate_metrics = evaluate_classification_candidate(
        candidate,
        split,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    return {
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "f1_macro_delta": (
            candidate_metrics["f1_macro"] - baseline_metrics["f1_macro"]
        ),
        "random_seed": random_seed,
        "validation_fraction": validation_fraction,
    }
