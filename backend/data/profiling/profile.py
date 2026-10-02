from __future__ import annotations

import pandas as pd

from backend.data.quality.checks import analyze_quality
from backend.data.schema.detector import detect_schema


def profile_dataset(df: pd.DataFrame) -> dict:
    """Build a JSON-compatible feature profile without changing the input."""
    quality = analyze_quality(df)
    schema = detect_schema(df)

    columns = [
        {
            "name": column,
            "dtype": str(df[column].dtype),
            "observed_count": int(df[column].notna().sum()),
            "unique_observed_count": int(df[column].nunique(dropna=True)),
        }
        for column in df.columns
    ]

    return {
        "schema_version": "1.0",
        "row_count": len(df),
        "column_count": len(df.columns),
        "schema": schema,
        "quality": quality,
        "columns": columns,
    }


def profile_classification_dataset(
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:
    """Profile development features and their classification target."""
    from backend.data.profiling.target import analyze_class_distribution

    target = analyze_class_distribution(X, y)
    report = profile_numeric_dataset(X)
    report["target"] = target
    return report


def profile_numeric_dataset(X: pd.DataFrame) -> dict:
    """Extend the feature profile with numeric statistics and exclusions."""
    from backend.data.profiling.numeric import analyze_numeric_distributions

    report = profile_dataset(X)
    columns = []
    skipped = []

    for name in report["schema"]["numeric_columns"]:
        try:
            numeric = analyze_numeric_distributions(
                X, numeric_columns=[name]
            )
        except ValueError as exc:
            skipped.append({
                "name": name,
                "reason": str(exc),
            })
        else:
            columns.extend(numeric["columns"])

    report["numeric_distribution"] = {
        "outlier_method": "iqr",
        "iqr_multiplier": 1.5,
        "standard_deviation_ddof": 0,
        "columns": columns,
        "skipped_columns": skipped,
    }
    return report
