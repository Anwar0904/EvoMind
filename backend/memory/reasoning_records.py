import json
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import UUID, uuid4

from jsonschema import Draft202012Validator, FormatChecker

from backend.agents.data_scientist_reasoning import (
    build_assessment_evidence,
    validate_dataset_reasoning,
)
from backend.memory.assessment_records import (
    load_assessment_record,
    memory_record_hash,
    validate_assessment_record,
)
from backend.memory.storage import LocalMemoryStore


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "reasoning-record.v1.schema.json"
)


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate_reasoning_record(
    record: dict,
    assessment_record: dict,
) -> None:
    """Check reasoning against its exact source assessment."""
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Reasoning record must contain finite JSON.") from exc

    error = next(_validator().iter_errors(record), None)
    if error is not None:
        raise ValueError(f"Invalid reasoning record: {error.message}")

    if str(UUID(record["record_id"])) != record["record_id"]:
        raise ValueError("Reasoning record ID must be canonical.")

    timestamp = datetime.fromisoformat(
        record["created_at"].replace("Z", "+00:00")
    )
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Reasoning timestamp must include a timezone.")

    validate_assessment_record(assessment_record)
    source = record["source_assessment"]

    if source["record_id"] != assessment_record["record_id"]:
        raise ValueError("Source assessment identity does not match.")

    if source["sha256"] != memory_record_hash(assessment_record):
        raise ValueError("Source assessment hash does not match.")

    assessment = assessment_record["assessment"]
    output = record["reasoning_output"]

    if output["assessment_status"] != assessment["status"]:
        raise ValueError("Reasoning contradicts the assessment status.")

    expected_evidence = build_assessment_evidence(assessment)
    if memory_record_hash(output["evidence"]) != memory_record_hash(
        expected_evidence
    ):
        raise ValueError("Reasoning evidence differs from the source assessment.")

    validate_dataset_reasoning(output["reasoning"], assessment)


def build_reasoning_record(
    reasoning_output: dict,
    assessment_record: dict,
) -> dict:
    """Create an independent record linked to its source content."""
    source = deepcopy(assessment_record)
    record = {
        "schema_version": "1.0",
        "record_kind": "dataset_reasoning",
        "record_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_assessment": {
            "record_id": source["record_id"],
            "sha256": memory_record_hash(source),
        },
        "reasoning_output": deepcopy(reasoning_output),
    }
    validate_reasoning_record(record, source)
    return record


def save_reasoning_record(
    record: dict,
    store: LocalMemoryStore,
    assessment_store: LocalMemoryStore,
) -> Path:
    """Validate against a persisted source before publishing."""
    snapshot = deepcopy(record)
    error = next(_validator().iter_errors(snapshot), None)
    if error is not None:
        raise ValueError(f"Invalid reasoning record: {error.message}")

    source = load_assessment_record(
        snapshot["source_assessment"]["record_id"],
        assessment_store,
    )
    validate_reasoning_record(snapshot, source)
    return store.save(snapshot)


def load_reasoning_record(
    record_id: str,
    store: LocalMemoryStore,
    assessment_store: LocalMemoryStore,
) -> dict:
    """Read reasoning and verify its persisted source link."""
    record = store.load(record_id)
    error = next(_validator().iter_errors(record), None)
    if error is not None:
        raise ValueError(f"Invalid reasoning record: {error.message}")

    source = load_assessment_record(
        record["source_assessment"]["record_id"],
        assessment_store,
    )
    validate_reasoning_record(record, source)
    return record
