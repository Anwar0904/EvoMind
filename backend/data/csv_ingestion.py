from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backend.ml.data_validation import validate_classification_inputs
from backend.ml.fingerprints import fingerprint_classification_data


@dataclass(frozen=True)
class LoadedClassificationCSV:
    """Loaded values and provenance; loading does not authorize search."""

    X: pd.DataFrame
    y: pd.Series
    provenance: dict


def load_classification_csv(
    path: str | Path,
    *,
    target_column: str,
    max_bytes: int = 10 * 1024 * 1024,
    max_rows: int = 100_000,
    max_columns: int = 256,
) -> LoadedClassificationCSV:
    """Read a bounded UTF-8 CSV without guessing targets or numeric types."""
    if not isinstance(path, (str, Path)):
        raise ValueError("Provide a local CSV path.")
    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("An explicit nonempty target column is required.")
    for name, value in (
        ("max_bytes", max_bytes),
        ("max_rows", max_rows),
        ("max_columns", max_columns),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    source = Path(path)
    if source.suffix.lower() != ".csv":
        raise ValueError("Only uncompressed .csv files are supported.")
    if not source.is_file():
        raise ValueError("CSV source must be an existing local file.")

    with source.open("rb") as stream:
        content = stream.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError("CSV exceeds the configured byte limit.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("CSV must use UTF-8 encoding.") from None
    if "\x00" in text:
        raise ValueError("CSV must not contain null characters.")

    rows = []
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = next(reader, None)
        if not header or any(not name.strip() for name in header):
            raise ValueError("CSV requires nonempty column names.")
        if len(header) != len(set(header)):
            raise ValueError("CSV column names must be unique.")
        if len(header) > max_columns:
            raise ValueError("CSV exceeds the configured column limit.")
        if target_column not in header:
            raise ValueError("The requested target column was not found.")
        if len(header) < 2:
            raise ValueError("CSV requires at least one feature column.")

        for row in reader:
            if len(row) != len(header):
                raise ValueError("Every CSV row must match the header width.")
            if len(rows) >= max_rows:
                raise ValueError("CSV exceeds the configured row limit.")
            rows.append(row)
    except csv.Error:
        raise ValueError("CSV contains malformed quoting or fields.") from None

    if not rows:
        raise ValueError("CSV requires at least one data row.")

    frame = pd.DataFrame(rows, columns=header)
    # Only empty fields are missing. Literal NA/null and leading zeros survive.
    frame = frame.mask(frame.eq(""))
    y = frame[target_column].copy(deep=True)
    X = frame.drop(columns=[target_column]).copy(deep=True)
    if y.dropna().str.strip().eq("").any():
        raise ValueError("Target labels must not be whitespace-only.")

    errors = validate_classification_inputs(X, y)
    if errors:
        rules = sorted({error["rule"] for error in errors})
        raise ValueError(f"Invalid classification CSV: {rules}")

    provenance = {
        "schema_version": "1.0",
        "source_format": "csv",
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "source_bytes": len(content),
        "target_column": target_column,
        "row_count": len(frame),
        "feature_count": len(X.columns),
        "parser": {
            "encoding": "utf-8-sig",
            "delimiter": ",",
            "header": True,
            "value_policy": "preserve_text",
            "missing_value_policy": "empty_fields_only",
            "blank_rows": "reject",
            "ragged_rows": "reject",
        },
        "limits": {
            "max_bytes": max_bytes,
            "max_rows": max_rows,
            "max_columns": max_columns,
        },
        "data_fingerprint": fingerprint_classification_data(X, y),
        "search_eligibility": "not_assessed",
    }
    return LoadedClassificationCSV(X=X, y=y, provenance=provenance)

def convert_csv_numeric_features(
    loaded: LoadedClassificationCSV,
    *,
    numeric_columns: list[str],
) -> LoadedClassificationCSV:
    """Convert explicitly selected features without fitting preprocessing."""
    from copy import deepcopy

    from backend.ml.data_validation import validate_feature_columns

    if not isinstance(loaded, LoadedClassificationCSV):
        raise ValueError("Expected a loaded classification CSV.")
    if (
        not isinstance(numeric_columns, list)
        or any(not isinstance(name, str) or not name for name in numeric_columns)
        or len(numeric_columns) != len(set(numeric_columns))
    ):
        raise ValueError("Numeric columns must be a list of unique names.")
    if any(name not in loaded.X.columns for name in numeric_columns):
        raise ValueError("A selected numeric feature was not found.")
    if not isinstance(loaded.provenance, dict):
        raise ValueError("CSV provenance is required.")
    if "numeric_conversion" in loaded.provenance:
        raise ValueError("Numeric conversion has already been recorded.")

    original_fingerprint = fingerprint_classification_data(loaded.X, loaded.y)
    if original_fingerprint != loaded.provenance.get("data_fingerprint"):
        raise ValueError("Loaded data differs from its recorded fingerprint.")

    X = loaded.X.copy(deep=True)
    y = loaded.y.copy(deep=True)
    for name in numeric_columns:
        observed = X[name].dropna()
        if not all(isinstance(value, str) for value in observed):
            raise ValueError("Numeric conversion requires original CSV text.")
        if not X[name].isna().any() and X[name].eq(y).all():
            raise ValueError("Resolve an exact target-copy feature before conversion.")
        try:
            # Empty fields remain missing; invalid text never becomes missing.
            X[name] = pd.to_numeric(X[name], errors="raise")
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "A selected numeric column contains invalid numeric text."
            ) from None

    categorical_columns = [
        name for name in X.columns if name not in numeric_columns
    ]
    errors = validate_feature_columns(
        X,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    if errors:
        rules = sorted({error["rule"] for error in errors})
        raise ValueError(f"Converted CSV features failed validation: {rules}")

    provenance = deepcopy(loaded.provenance)
    provenance["ingested_data_fingerprint"] = deepcopy(original_fingerprint)
    provenance["data_fingerprint"] = fingerprint_classification_data(X, y)
    provenance["numeric_conversion"] = {
        "selection": "explicit",
        "numeric_columns": list(numeric_columns),
        "categorical_columns": categorical_columns,
        "invalid_values": "reject",
        "missing_values": "preserve",
        "target_conversion": "none",
    }
    provenance["search_eligibility"] = "not_assessed"
    return LoadedClassificationCSV(X=X, y=y, provenance=provenance)
