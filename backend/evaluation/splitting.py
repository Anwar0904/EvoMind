from dataclasses import dataclass
import math

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.ml.data_validation import validate_classification_inputs


@dataclass(frozen=True)
class ClassificationSplit:
    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series


def split_classification_data(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
) -> ClassificationSplit:
    """Create a reproducible stratified holdout for independent rows."""
    errors = validate_classification_inputs(X, y)
    if errors:
        raise ValueError(f"Invalid classification inputs: {errors}")

    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not math.isfinite(validation_fraction)
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be between 0 and 1.")

    if type(random_seed) is not int or not 0 <= random_seed <= 4294967295:
        raise ValueError("random_seed must be an integer from 0 to 4294967295.")

    counts = y.value_counts()
    if (counts < 2).any():
        raise ValueError("Each class needs at least two rows for this split.")

    class_count = len(counts)
    validation_count = math.ceil(len(y) * validation_fraction)
    training_count = len(y) - validation_count

    if min(validation_count, training_count) < class_count:
        raise ValueError(
            "Both partitions must have enough rows to include every class."
        )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X,
        y,
        test_size=float(validation_fraction),
        random_state=random_seed,
        stratify=y,
    )

    # Very small or highly imbalanced data may still lose a class.
    if (
        y_train.nunique() != class_count
        or y_validation.nunique() != class_count
    ):
        raise ValueError(
            "The split did not retain every class in both partitions. "
            "Use more data or revise the evaluation protocol."
        )

    return ClassificationSplit(
        X_train=X_train.copy(),
        X_validation=X_validation.copy(),
        y_train=y_train.copy(),
        y_validation=y_validation.copy(),
    )