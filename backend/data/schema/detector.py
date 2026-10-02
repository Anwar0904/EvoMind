from __future__ import annotations

from numbers import Real

import numpy as np
import pandas as pd


def detect_schema(df: pd.DataFrame) -> dict:
    """Describe column types without converting or changing their values."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Dataset cannot be empty.")
    if not df.columns.is_unique:
        raise ValueError("Column names must be unique.")
    if any(not isinstance(name, str) or not name for name in df.columns):
        raise ValueError("Column names must be nonempty strings.")

    result = {
        "numeric_columns": [],
        "categorical_columns": [],
        "boolean_columns": [],
        "datetime_columns": [],
        "unsupported_columns": [],
    }

    for name in df.columns:
        values = df[name]
        dtype = values.dtype
        observed = values.dropna()

        if pd.api.types.is_bool_dtype(dtype):
            group = "boolean_columns"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            group = "datetime_columns"
        elif (
            pd.api.types.is_complex_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
        ):
            group = "unsupported_columns"
        elif pd.api.types.is_numeric_dtype(dtype):
            group = "numeric_columns"
        elif observed.empty:
            # Missingness is reported separately by the quality checker.
            group = "categorical_columns"
        elif all(isinstance(value, (bool, np.bool_)) for value in observed):
            group = "boolean_columns"
        elif all(
            isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            for value in observed
        ):
            group = "numeric_columns"
        elif all(isinstance(value, str) for value in observed):
            group = "categorical_columns"
        else:
            group = "unsupported_columns"

        result[group].append(name)

    return result
