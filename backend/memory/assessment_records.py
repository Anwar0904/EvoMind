import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from backend.agents.assessment_validation import validate_dataset_assessment
from backend.agents.data_scientist import assess_classification_dataset
from backend.evolution.environment import current_search_environment
from backend.memory.storage import LocalMemoryStore
from backend.ml.fingerprints import fingerprint_classification_data


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "assessment-record.v1.schema.json"
)


def memory_record_hash(record: dict) -> str:
    """Hash canonical finite JSON; this is not an authenticity signature."""
    content = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate_assessment_record(record: dict) -> None:
    """Validate record structure and internal assessment consistency."""
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Assessment record must contain finite JSON.") from exc

    error = next(_validator().iter_errors(record), None)
    if error is not None:
        raise ValueError(f"Invalid assessment record: {error.message}")

    if str(UUID(record["record_id"])) != record["record_id"]:
        raise ValueError("record_id must use canonical UUID formatting.")

    timestamp = datetime.fromisoformat(
        record["created_at"].replace("Z", "+00:00")
    )
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("created_at must include a timezone.")

    for name in ("dataset_version_id", "evaluation_protocol_id"):
        if not record[name].strip():
            raise ValueError(f"{name} must not be blank.")

    validate_dataset_assessment(record["assessment"])
    fingerprint = record["data_fingerprint"]
    profile = record["assessment"]["profile"]
    if (
        fingerprint["rows"] != profile["row_count"]
        or fingerprint["feature_count"] != profile["column_count"]
    ):
        raise ValueError("Fingerprint dimensions contradict the assessment.")


def _reassess(assessment: dict, X: pd.DataFrame, y: pd.Series) -> dict:
    split = assessment["split_check"]
    return assess_classification_dataset(
        X,
        y,
        validation_fraction=split["validation_fraction"],
        random_seed=split["random_seed"],
    )


def build_assessment_record(
    assessment: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    dataset_version_id: str,
    evaluation_protocol_id: str,
) -> dict:
    """Bind a recomputed assessment to supplied development data."""
    validate_dataset_assessment(assessment)
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")

    snapshot = deepcopy(assessment)
    features = X.copy(deep=True)
    target = y.copy(deep=True)
    if snapshot != _reassess(snapshot, features, target):
        raise ValueError("Assessment does not match the supplied data.")

    record = {
        "schema_version": "1.0",
        "record_kind": "dataset_assessment",
        "record_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version_id": dataset_version_id,
        "evaluation_protocol_id": evaluation_protocol_id,
        "data_fingerprint": fingerprint_classification_data(features, target),
        "environment": current_search_environment(),
        "assessment": snapshot,
    }
    validate_assessment_record(record)
    return record


def verify_assessment_record(
    record: dict,
    X: pd.DataFrame,
    y: pd.Series,
) -> None:
    """Verify recorded environment, data identity, and recomputed assessment."""
    validate_assessment_record(record)
    if record["environment"] != current_search_environment():
        raise ValueError("Assessment environment differs from this runtime.")
    if fingerprint_classification_data(X, y) != record["data_fingerprint"]:
        raise ValueError("Development data differs from the recorded fingerprint.")
    if _reassess(record["assessment"], X, y) != record["assessment"]:
        raise ValueError("Recorded assessment differs from recomputed evidence.")


def save_assessment_record(record: dict, store: LocalMemoryStore) -> Path:
    validate_assessment_record(record)
    return store.save(record)


def load_assessment_record(
    record_id: str,
    store: LocalMemoryStore,
) -> dict:
    record = store.load(record_id)
    validate_assessment_record(record)
    return record
