from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backend.ml.data_validation import validate_feature_columns


def analyze_numeric_distributions(
    X: pd.DataFrame,
    *,
    numeric_columns: list[str],
) -> dict:
    """Describe validated numeric development features without modifying them."""
    errors = validate_feature_columns(
        X,
        numeric_columns=numeric_columns,
        categorical_columns=[],
    )
    if errors:
        raise ValueError(f"Invalid numeric features: {errors}")

    columns = []
    for name in numeric_columns:
        values = X[name].dropna().astype("float64")

        with np.errstate(over="ignore", invalid="ignore"):
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            statistics = {
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "standard_deviation": float(values.std(ddof=0)),
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_outlier_bound": lower,
                "upper_outlier_bound": upper,
            }

        if not all(math.isfinite(value) for value in statistics.values()):
            raise ValueError(
                f"Numeric statistics for {name!r} exceed finite float64 limits."
            )

        outlier_count = int(((values < lower) | (values > upper)).sum())
        columns.append({
            "name": name,
            "observed_count": len(values),
            "missing_count": int(X[name].isna().sum()),
            **statistics,
            "outlier_count": outlier_count,
            "outlier_percentage": 100.0 * outlier_count / len(values),
        })

    return {
        "outlier_method": "iqr",
        "iqr_multiplier": 1.5,
        "standard_deviation_ddof": 0,
        "columns": columns,
    }
