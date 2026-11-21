"""Strict CSV preparation with random regression splits and reserved test rows."""
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _prepare_regression_frame(path, *, target_column, numeric_columns,
                           test_fraction=0.2, validation_fraction=0.2,
                           test_seed=42, validation_seed=17):
    for fraction in (test_fraction, validation_fraction):
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
            raise ValueError("Split fractions must be between zero and one.")
    for seed in (test_seed, validation_seed):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seeds must be unsigned 32-bit integers.")
    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("Select a target column.")
    if not isinstance(numeric_columns, list) or any(not isinstance(c, str) for c in numeric_columns):
        raise ValueError("Numeric columns must be a list of names.")
    if len(numeric_columns) != len(set(numeric_columns)):
        raise ValueError("Numeric columns must be unique.")
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Use an uncompressed CSV.")
    with path.open("rb") as stream:
        content = stream.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("CSV exceeds 10 MiB.")
    text = content.decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError("CSV contains null characters.")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header = next(reader, [])
    if (not 2 <= len(header) <= 256 or any(not h.strip() for h in header)
            or len(header) != len(set(header)) or target_column not in header):
        raise ValueError("Invalid CSV header or target column.")
    rows = []
    for row in reader:
        if len(row) != len(header) or len(rows) >= 100_000:
            raise ValueError("Malformed row or row limit exceeded.")
        rows.append(row)
    if len(rows) < 20:
        raise ValueError("Regression search requires at least 20 rows.")
    frame = pd.DataFrame(rows, columns=header).replace("", np.nan)
    y = pd.to_numeric(frame.pop(target_column), errors="raise").astype(float)
    if not np.isfinite(y).all() or y.nunique() < 2:
        raise ValueError("Target must be finite, nonmissing and nonconstant.")
    if any(c not in frame for c in numeric_columns):
        raise ValueError("Numeric selection contains unknown columns or the target.")
    for col in numeric_columns:
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype(float)
        if np.isinf(frame[col]).any():
            raise ValueError("Numeric features must not contain infinity.")
    categorical = [c for c in frame if c not in numeric_columns]
    dev_ids, test_ids = train_test_split(np.arange(len(y)), test_size=test_fraction,
                                       random_state=test_seed)
    train_ids, val_ids = train_test_split(dev_ids, test_size=validation_fraction,
                                        random_state=validation_seed)
    if min(len(train_ids), len(val_ids), len(test_ids)) < 2 or len(train_ids) < 7:
        raise ValueError("Split is too small for regression search.")
    if y.iloc[train_ids].nunique() < 2 or y.iloc[val_ids].nunique() < 2:
        raise ValueError("Training and validation targets must be nonconstant.")
    dev = frame.iloc[dev_ids]
    if dev.duplicated().any():
        raise ValueError("Development feature rows repeat; review grouping before search.")
    if any(dev[c].isna().all() for c in frame):
        raise ValueError("Development contains an entirely missing feature.")
    for c in numeric_columns:
        if np.array_equal(dev[c].to_numpy(), y.iloc[dev_ids].to_numpy()):
            raise ValueError("Development contains an exact target-copy feature.")
    provenance = {
        "source_sha256": hashlib.sha256(content).hexdigest(), "source_bytes": len(content),
        "target_column": target_column, "numeric_columns": numeric_columns,
        "categorical_columns": categorical, "row_count": len(y),
        "partition": {"method": "random_holdout", "test_seed": test_seed,
                      "validation_seed": validation_seed, "test_fraction": test_fraction,
                      "validation_fraction": validation_fraction,
                      "train_indices": train_ids.tolist(), "validation_indices": val_ids.tolist(),
                      "reserved_test_indices": test_ids.tolist(), "test_used_for_search": False},
        "leakage_assessment": "not_certified",
    }
    return frame, y, categorical, provenance


def prepare_regression_csv(path, *, target_column, numeric_columns,
                           test_fraction=0.2, validation_fraction=0.2,
                           test_seed=42, validation_seed=17):
    """Prepare development inputs without returning reserved test values."""
    frame, y, categorical, provenance = _prepare_regression_frame(
        path, target_column=target_column, numeric_columns=numeric_columns,
        test_fraction=test_fraction, validation_fraction=validation_fraction,
        test_seed=test_seed, validation_seed=validation_seed)
    parts = provenance["partition"]
    train_ids, val_ids = parts["train_indices"], parts["validation_indices"]
    return (frame.iloc[train_ids], y.iloc[train_ids],
            frame.iloc[val_ids], y.iloc[val_ids], categorical, provenance)
