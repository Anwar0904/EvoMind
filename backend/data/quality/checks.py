from __future__ import annotations

import pandas as pd


def analyze_quality(df: pd.DataFrame) -> dict:
    """
    Analyze basic dataset quality issues.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    return {
        "missing_values": {},
        "duplicate_rows": 0,
        "constant_columns": [],
    }
