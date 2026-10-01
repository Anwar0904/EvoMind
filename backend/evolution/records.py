from backend.evolution.lineage import validate_generation_lineage

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from jsonschema import Draft202012Validator, FormatChecker

from backend.evolution.storage import LocalSearchStore


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "search-result.v1.schema.json"
)


def validate_search_record(record: dict) -> None:
    """Reject malformed or internally inconsistent search records."""
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Search record must contain finite JSON values.") from exc

    if not isinstance(record, dict):
        raise ValueError("Search record must be a dictionary.")

    search_id = record.get("search_id")
    if not isinstance(search_id, str):
        raise ValueError("search_id must be a UUID string.")
    try:
        UUID(search_id)
    except ValueError as exc:
        raise ValueError("search_id must be a valid UUID.") from exc

    created_at = record.get("created_at")
    if not isinstance(created_at, str) or "T" not in created_at:
        raise ValueError("created_at must be an ISO timestamp with timezone.")
    try:
        timestamp = datetime.fromisoformat(
            created_at.replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise ValueError("created_at must be a valid timestamp.") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("created_at must include a timezone.")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    error = next(validator.iter_errors(record), None)
    if error is not None:
        raise ValueError(f"Invalid search record: {error.message}")

    result = record["result"]
    history = result["history"]
    total = 0
    for index, generation in enumerate(history, start=1):
        if generation["generation"] != index:
            raise ValueError("Search generations must be sequential.")
        total += generation["new_evaluations"]
        if generation["total_evaluations"] != total:
            raise ValueError("Generation evaluation totals are inconsistent.")
        survivors = generation["survivors"]
        if any(entry["converged"] is not True for entry in survivors):
            raise ValueError("Survivors must be converged.")
        scores = [entry["metrics"]["f1_macro"] for entry in survivors]
        if scores != sorted(scores, reverse=True):
            raise ValueError("Survivors must be ranked by descending macro F1.")

    if result["total_evaluations"] != total:
        raise ValueError("Search evaluation total does not match history.")
    if result["survivors"] != history[-1]["survivors"]:
        raise ValueError("Final survivors do not match the last generation.")
    if result["best_pipeline"] != result["survivors"][0]["pipeline"]:
        raise ValueError("Best pipeline does not match the first survivor.")

    for generation in record["result"]["history"]:
        validate_generation_lineage(generation)


def build_search_record(
    result: dict,
    *,
    dataset_version_id: str,
    evaluation_protocol_id: str,
    configuration: dict,
    search_id: str | None = None,
) -> dict:
    """Build an independent, versioned snapshot of a returned search."""
    record = {
        "schema_version": "1.0",
        "search_id": str(uuid4()) if search_id is None else search_id,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_version_id": dataset_version_id,
        "evaluation_protocol_id": evaluation_protocol_id,
        "configuration": deepcopy(configuration),
        "result": deepcopy(result),
    }
    validate_search_record(record)
    return record


def save_search_record(record: dict, store: LocalSearchStore) -> Path:
    """Validate a record before publishing it to local storage."""
    validate_search_record(record)
    return store.save(record)
