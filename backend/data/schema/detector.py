from __future__ import annotations

import pandas as pd


def detect_schema(df: pd.DataFrame) -> dict:
    """
    Detect dataset column types.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    numeric_columns = []
    categorical_columns = []
    boolean_columns = []
    datetime_columns = []

    for column in df.columns:
        dtype = df[column].dtype

        if pd.api.types.is_bool_dtype(dtype):
            boolean_columns.append(column)

        elif pd.api.types.is_numeric_dtype(dtype):
            numeric_columns.append(column)

        elif pd.api.types.is_datetime64_any_dtype(dtype):
            datetime_columns.append(column)

        else:
            categorical_columns.append(column)

    return {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "boolean_columns": boolean_columns,
        "datetime_columns": datetime_columns,
    }
