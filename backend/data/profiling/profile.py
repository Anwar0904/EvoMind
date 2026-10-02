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
    report = profile_dataset(X)
    report["target"] = target
    return report
