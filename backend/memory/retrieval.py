import math
from copy import deepcopy
from datetime import datetime
from uuid import UUID

import pandas as pd

from backend.evolution.environment import current_search_environment
from backend.memory.assessment_records import (
    load_assessment_record,
    verify_assessment_record,
)
from backend.memory.storage import LocalMemoryStore
from backend.ml.fingerprints import fingerprint_classification_data


def find_verified_assessments(
    X: pd.DataFrame,
    y: pd.Series,
    store: LocalMemoryStore,
    *,
    dataset_version_id: str,
    evaluation_protocol_id: str,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
    limit: int = 5,
    max_records: int = 1000,
) -> dict:
    """Retrieve verified assessments for the exact development context."""
    for name, value in (
        ("dataset_version_id", dataset_version_id),
        ("evaluation_protocol_id", evaluation_protocol_id),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string.")

    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not math.isfinite(validation_fraction)
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be between 0 and 1.")

    if type(random_seed) is not int or not 0 <= random_seed <= 4294967295:
        raise ValueError("random_seed must be an integer from 0 to 4294967295.")

    for name, value in (("limit", limit), ("max_records", max_records)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    if limit > max_records:
        raise ValueError("limit cannot exceed max_records.")

    features = X.copy(deep=True) if isinstance(X, pd.DataFrame) else X
    target = y.copy(deep=True) if isinstance(y, pd.Series) else y
    fingerprint = fingerprint_classification_data(features, target)
    environment = current_search_environment()

    record_ids = []
    for path in store.root.iterdir():
        if path.name.startswith(".") or path.suffix != ".json":
            continue
        if not path.is_file():
            raise ValueError("Assessment JSON entry must be a file.")
        try:
            canonical_id = str(UUID(path.stem))
        except ValueError as exc:
            raise ValueError(
                f"Invalid assessment record filename: {path.name}"
            ) from exc
        if path.name != f"{canonical_id}.json":
            raise ValueError("Assessment record filename must be canonical.")
        record_ids.append(canonical_id)
        if len(record_ids) > max_records:
            raise ValueError(
                "Assessment store exceeds max_records; narrow the store "
                "or increase the explicit scan budget."
            )

    excluded = {
        "metadata_mismatch": 0,
        "data_mismatch": 0,
        "split_mismatch": 0,
        "environment_mismatch": 0,
    }
    matches = []

    for record_id in sorted(record_ids):
        record = load_assessment_record(record_id, store)

        if (
            record["dataset_version_id"] != dataset_version_id
            or record["evaluation_protocol_id"] != evaluation_protocol_id
        ):
            excluded["metadata_mismatch"] += 1
            continue

        if record["data_fingerprint"] != fingerprint:
            excluded["data_mismatch"] += 1
            continue

        split = record["assessment"]["split_check"]
        if (
            split["validation_fraction"] != validation_fraction
            or split["random_seed"] != random_seed
        ):
            excluded["split_mismatch"] += 1
            continue

        if record["environment"] != environment:
            excluded["environment_mismatch"] += 1
            continue

        verify_assessment_record(record, features, target)
        matches.append(record)

    matches.sort(
        key=lambda record: (
            datetime.fromisoformat(
                record["created_at"].replace("Z", "+00:00")
            ),
            record["record_id"],
        ),
        reverse=True,
    )

    return {
        "match_policy": "exact_development_context",
        "scanned_record_count": len(record_ids),
        "verified_match_count": len(matches),
        "returned_record_count": min(limit, len(matches)),
        "excluded_counts": excluded,
        "records": deepcopy(matches[:limit]),
    }
