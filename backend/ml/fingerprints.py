import hashlib
import json
import math

import numpy as np
import pandas as pd

from backend.ml.data_validation import validate_classification_inputs


ALGORITHM = "evomind-tabular-sha256-v1"


def _scalar(value):
    """Encode supported scalar values without confusing their types."""
    if value is None or value is pd.NA or value is pd.NaT:
        return ["missing"]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        if math.isnan(value):
            return ["missing"]
        if not math.isfinite(value):
            raise ValueError("Fingerprint values must not contain infinity.")
        return ["float", value.hex()]
    if isinstance(value, str):
        return ["str", value]
    raise ValueError(
        f"Unsupported fingerprint scalar type: {type(value).__name__}"
    )


def _dtype(dtype):
    description = {"name": str(dtype)}
    if isinstance(dtype, pd.CategoricalDtype):
        description["categories"] = [_scalar(v) for v in dtype.categories]
        description["ordered"] = bool(dtype.ordered)
    return description


def fingerprint_classification_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:
    """Fingerprint ordered features, labels, identifiers, and type metadata."""
    errors = validate_classification_inputs(X, y)
    if errors:
        raise ValueError(f"Invalid classification inputs: {errors}")
    if isinstance(X.index, pd.MultiIndex):
        raise ValueError("MultiIndex row identifiers are not supported.")

    header = {
        "algorithm": ALGORITHM,
        "rows": len(X),
        "columns": [_scalar(name) for name in X.columns],
        "column_index_name": _scalar(X.columns.name),
        "feature_dtypes": [_dtype(dtype) for dtype in X.dtypes],
        "target_name": _scalar(y.name),
        "target_dtype": _dtype(y.dtype),
        "row_index_name": _scalar(X.index.name),
        "row_index_dtype": _dtype(X.index.dtype),
    }
    digest = hashlib.sha256()

    def update(value):
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        digest.update(encoded.encode("utf-8"))
        digest.update(b"\n")

    update(header)
    for identifier, values, label in zip(
        X.index,
        X.itertuples(index=False, name=None),
        y,
    ):
        update([
            _scalar(identifier),
            [_scalar(value) for value in values],
            _scalar(label),
        ])

    return {
        "algorithm": ALGORITHM,
        "sha256": digest.hexdigest(),
        "rows": len(X),
        "feature_count": len(X.columns),
    }
