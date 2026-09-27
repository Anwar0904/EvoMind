import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from backend.ml.data_validation import validate_classification_inputs


def evaluate_classification(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict[str, float]:
    """Calculate label-based metrics for aligned classification results."""
    if not isinstance(y_true, pd.Series) or not isinstance(y_pred, pd.Series):
        raise ValueError("True and predicted labels must be pandas Series.")

    if len(y_true) != len(y_pred):
        raise ValueError("True and predicted labels must have equal lengths.")

    if not y_true.index.equals(y_pred.index):
        raise ValueError("True and predicted label indexes must match in order.")

    # Reuse target checks without supplying any real feature data.
    placeholder = "__evaluation_placeholder__"
    while placeholder == y_true.name or placeholder == y_pred.name:
        placeholder += "_"

    dummy_features = pd.DataFrame(
        {placeholder: np.zeros(len(y_true))},
        index=y_true.index,
    )

    true_errors = validate_classification_inputs(dummy_features, y_true)
    if true_errors:
        raise ValueError(f"Invalid validation labels: {true_errors}")

    predicted_errors = validate_classification_inputs(dummy_features, y_pred)

    # A classifier may legitimately predict just one class.
    predicted_errors = [
        error for error in predicted_errors
        if error["rule"] != "single_class"
    ]
    if predicted_errors:
        raise ValueError(f"Invalid predictions: {predicted_errors}")

    if not y_pred.isin(y_true.unique()).all():
        raise ValueError(
            "Predictions contain labels absent from this validation set."
        )

    # Each class present in the validation target gets equal weight.
    labels = y_true.unique().tolist()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
    }