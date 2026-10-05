from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.data.csv_ingestion import (
    convert_csv_numeric_features,
    load_classification_csv,
)
from backend.evaluation.splitting import split_classification_data
from backend.ml.fingerprints import fingerprint_classification_data


@dataclass(frozen=True)
class PreparedClassificationCSV:
    """Separate development inputs from reserved final-test inputs."""

    X_development: pd.DataFrame
    y_development: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    assessment: dict
    provenance: dict


def prepare_classification_csv(
    path: str | Path,
    *,
    target_column: str,
    numeric_columns: list[str],
    test_fraction: float = 0.2,
    test_seed: int = 42,
    validation_fraction: float = 0.2,
    validation_seed: int = 17,
    max_bytes: int = 10 * 1024 * 1024,
    max_rows: int = 100_000,
    max_columns: int = 256,
) -> PreparedClassificationCSV:
    """Load, explicitly type, reserve test rows, and assess development data."""
    loaded = load_classification_csv(
        path,
        target_column=target_column,
        max_bytes=max_bytes,
        max_rows=max_rows,
        max_columns=max_columns,
    )
    converted = convert_csv_numeric_features(
        loaded, numeric_columns=numeric_columns,
    )
    outer = split_classification_data(
        converted.X,
        converted.y,
        validation_fraction=test_fraction,
        random_seed=test_seed,
    )
    assessment = assess_classification_dataset(
        outer.X_train,
        outer.y_train,
        validation_fraction=validation_fraction,
        random_seed=validation_seed,
    )

    provenance = deepcopy(converted.provenance)
    provenance["search_eligibility"] = assessment["status"]
    provenance["partition"] = {
        "method": "stratified_random_holdout",
        "test_fraction": test_fraction,
        "test_seed": test_seed,
        "validation_fraction": validation_fraction,
        "validation_seed": validation_seed,
        "development_rows": len(outer.y_train),
        "reserved_test_rows": len(outer.y_validation),
        "development_fingerprint": fingerprint_classification_data(
            outer.X_train, outer.y_train,
        ),
        "reserved_test_fingerprint": fingerprint_classification_data(
            outer.X_validation, outer.y_validation,
        ),
        "assessment_scope": "development_only",
        "test_used_for_search": False,
    }
    provenance["leakage_assessment"] = "not_certified"
    return PreparedClassificationCSV(
        X_development=outer.X_train.copy(deep=True),
        y_development=outer.y_train.copy(deep=True),
        X_test=outer.X_validation.copy(deep=True),
        y_test=outer.y_validation.copy(deep=True),
        assessment=deepcopy(assessment),
        provenance=provenance,
    )
