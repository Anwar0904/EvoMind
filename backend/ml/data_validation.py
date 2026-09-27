import numpy as np
import pandas as pd
from sklearn.utils.multiclass import type_of_target


def validate_classification_inputs(
    X: object,
    y: object,
) -> list[dict[str, str]]:
    """Check basic feature-table and classification-target consistency."""
    errors = []

    def add(path: str, rule: str, message: str) -> None:
        errors.append({
            "path": path,
            "rule": rule,
            "message": message,
        })

    if not isinstance(X, pd.DataFrame):
        add("X", "type", "Features must be a pandas DataFrame.")

    if not isinstance(y, pd.Series):
        add("y", "type", "Target must be a pandas Series.")

    if errors:
        return errors

    if X.empty:
        add("X", "empty", "Features must contain rows and columns.")

    if not X.columns.is_unique:
        add("X.columns", "duplicate", "Feature column names must be unique.")

    if any(not isinstance(name, str) or not name for name in X.columns):
        add(
            "X.columns",
            "column_name",
            "Column names must be nonempty strings.",
        )

    if len(X) != len(y):
        add(
            "y",
            "length",
            "Features and target must have the same row count.",
        )
    elif not X.index.equals(y.index):
        add(
            "y.index",
            "alignment",
            "Feature and target indexes must match in order.",
        )

    if not X.index.is_unique or not y.index.is_unique:
        add("index", "duplicate", "Row indexes must be unique.")

    if y.empty:
        add("y", "empty", "Target must contain labels.")
        return errors

    if y.isna().any():
        add(
            "y",
            "missing_target",
            "Target labels must not contain missing values.",
        )
        return errors

    if y.name is not None and y.name in X.columns:
        add(
            "X.columns",
            "target_in_features",
            "Remove the named target column from the feature table.",
        )

    # Initial support: text, boolean, or real numeric class labels.
    labels = y.tolist()

    if all(isinstance(value, str) for value in labels):
        pass
    elif all(isinstance(value, (bool, np.bool_)) for value in labels):
        pass
    elif all(
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        for value in labels
    ):
        if any(
            isinstance(value, (float, np.floating))
            and not np.isfinite(value)
            for value in labels
        ):
            add(
                "y",
                "nonfinite_target",
                "Numeric target labels must be finite.",
            )
            return errors
    else:
        add(
            "y",
            "label_type",
            "Use consistently typed text, boolean, or real numeric labels.",
        )
        return errors

    try:
        target_kind = type_of_target(y)
    except (TypeError, ValueError):
        add("y", "target_type", "The target could not be interpreted.")
        return errors

    if target_kind not in {"binary", "multiclass"}:
        add(
            "y",
            "classification_target",
            "Expected binary or multiclass labels, not continuous values.",
        )

    if y.nunique() < 2:
        add(
            "y",
            "single_class",
            "Training requires at least two target classes.",
        )

    return errors


def validate_feature_columns(
    X: object,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> list[dict[str, str]]:
    """Check selected training features for the initial pipeline."""
    errors = []

    def add(path: str, rule: str, message: str) -> None:
        errors.append({
            "path": path,
            "rule": rule,
            "message": message,
        })

    if not isinstance(X, pd.DataFrame):
        add("X", "type", "Features must be a pandas DataFrame.")
        return errors

    if not X.columns.is_unique:
        add(
            "X.columns",
            "duplicate",
            "Feature column names must be unique.",
        )
        return errors

    for columns in (numeric_columns, categorical_columns):
        if not isinstance(columns, list):
            add("columns", "type", "Feature selections must be lists.")
            return errors

        if any(not isinstance(name, str) or not name for name in columns):
            add(
                "columns",
                "column_name",
                "Selected names must be nonempty strings.",
            )
            return errors

    selected = numeric_columns + categorical_columns

    if not selected:
        add(
            "columns",
            "empty_selection",
            "Select at least one feature.",
        )
        return errors

    if len(selected) != len(set(selected)):
        add(
            "columns",
            "duplicate_selection",
            "Select each feature only once.",
        )
        return errors

    for name in selected:
        if name not in X.columns:
            add(
                f"X.{name}",
                "missing_column",
                "Selected column was not found.",
            )

    if errors:
        return errors

    for name in selected:
        values = X[name].dropna()

        if values.empty:
            add(
                f"X.{name}",
                "empty_feature",
                "Selected training column has no observed values.",
            )
            continue

        if name in numeric_columns:
            valid_types = all(
                isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
                for value in values
            )

            if not valid_types:
                add(
                    f"X.{name}",
                    "numeric_type",
                    "Numeric features must contain real numbers.",
                )
                continue

            try:
                finite = np.isfinite(
                    np.asarray(values.tolist(), dtype=np.float64)
                ).all()
            except (TypeError, ValueError, OverflowError):
                finite = False

            if not finite:
                add(
                    f"X.{name}",
                    "nonfinite_feature",
                    "Values must be finite and representable as float64.",
                )
        else:
            if not all(isinstance(value, str) for value in values):
                add(
                    f"X.{name}",
                    "categorical_type",
                    "Initial categorical support requires text values.",
                )

    return errors