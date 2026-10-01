import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from backend.evolution.records import validate_search_record
from backend.evolution.storage import LocalSearchStore


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "final-evaluation.v1.schema.json"
)


def search_record_hash(search_record: dict) -> str:
    """Hash the canonical JSON representation of a search record."""
    content = json.dumps(
        search_record,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def validate_final_evaluation_record(
    record: dict,
    search_record: dict,
) -> None:
    """Validate report structure and its link to a search record."""
    validate_search_record(search_record)
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Final report must contain finite JSON values.") from exc

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    error = next(validator.iter_errors(record), None)
    if error is not None:
        raise ValueError(f"Invalid final evaluation record: {error.message}")

    created_at = record["created_at"]
    if "T" not in created_at:
        raise ValueError("Final report timestamp must include time and timezone.")
    try:
        timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Invalid final report timestamp.") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Final report timestamp must include a timezone.")

    if record["search_id"] != search_record["search_id"]:
        raise ValueError("Final report search ID does not match.")
    if record["source_search_sha256"] != search_record_hash(search_record):
        raise ValueError("Final report source search hash does not match.")
    if record["dataset_version_id"] != search_record["dataset_version_id"]:
        raise ValueError("Final report dataset version does not match.")
    if record["selected_pipeline"] != search_record["result"]["best_pipeline"]:
        raise ValueError("Final report selected pipeline does not match.")


def build_final_evaluation_record(
    report: dict,
    search_record: dict,
    *,
    test_protocol_id: str,
) -> dict:
    """Build an independent final report linked to the selected search."""
    validate_search_record(search_record)
    record = {
        "schema_version": "1.0",
        "search_id": search_record["search_id"],
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_search_sha256": search_record_hash(search_record),
        "dataset_version_id": search_record["dataset_version_id"],
        "test_protocol_id": test_protocol_id,
        "selected_pipeline": deepcopy(search_record["result"]["best_pipeline"]),
        "report": deepcopy(report),
    }
    validate_final_evaluation_record(record, search_record)
    return record


def save_final_evaluation_record(
    record: dict,
    *,
    search_store: LocalSearchStore,
    final_store: LocalSearchStore,
) -> Path:
    """Verify against the persisted search before saving its final report."""
    if not isinstance(record, dict):
        raise ValueError("Final report must be a dictionary.")
    source = search_store.load(record.get("search_id"))
    validate_final_evaluation_record(record, source)
    return final_store.save(record)
