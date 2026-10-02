from __future__ import annotations

import pandas as pd


def analyze_quality(df: pd.DataFrame) -> dict:
    """Report quality issues without changing or removing dataset rows."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Dataset cannot be empty.")
    if not df.columns.is_unique:
        raise ValueError("Column names must be unique.")
    if any(not isinstance(name, str) or not name for name in df.columns):
        raise ValueError("Column names must be nonempty strings.")

    missing_values = {}
    constant_columns = []
    all_missing_columns = []

    for column in df.columns:
        values = df[column]
        missing_count = int(values.isna().sum())
        missing_values[column] = {
            "count": missing_count,
            "percentage": 100.0 * missing_count / len(df),
        }

        observed = values.dropna()
        if observed.empty:
            all_missing_columns.append(column)
        elif observed.nunique() == 1:
            constant_columns.append(column)

    return {
        "missing_values": missing_values,
        "duplicate_rows": int(df.duplicated(keep="first").sum()),
        "constant_columns": constant_columns,
        "all_missing_columns": all_missing_columns,
    }
