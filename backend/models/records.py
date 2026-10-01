import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from jsonschema import Draft202012Validator, FormatChecker

from backend.evaluation.records import validate_final_evaluation_record
from backend.evolution.storage import LocalSearchStore
from backend.models.storage import LocalModelStore


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts/model-link.v1.schema.json"
)


def _record_hash(record: dict) -> str:
    content = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _validate_structure(record: dict) -> None:
    if not isinstance(record, dict):
        raise ValueError("Model link must be a dictionary.")
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Model link must contain finite JSON values.") from exc

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = list(validator.iter_errors(record))
    if errors:
        raise ValueError(f"Invalid model link: {errors[0].message}")

    for name in ("model_id", "search_id"):
        try:
            UUID(record[name])
        except ValueError as exc:
            raise ValueError(f"Invalid {name}.") from exc
    try:
        timestamp = datetime.fromisoformat(
            record["created_at"].replace("Z", "+00:00")
        )
        if "T" not in record["created_at"] or timestamp.utcoffset() is None:
            raise ValueError("A timezone-aware timestamp is required.")
    except ValueError as exc:
        raise ValueError("Invalid model-link timestamp.") from exc


def validate_model_link(
    record: dict,
    *,
    model_store: LocalModelStore,
    search_store: LocalSearchStore,
    final_store: LocalSearchStore,
) -> None:
    """Verify saved sources without deserializing the model."""
    _validate_structure(record)
    search = search_store.load(record["search_id"])
    final = final_store.load(record["search_id"])
    validate_final_evaluation_record(final, search)
    manifest = model_store.inspect(record["model_id"])

    expected = {
        "model_id": manifest["model_id"],
        "search_id": search["search_id"],
        "pipeline_sha256": manifest["pipeline_sha256"],
        "model_manifest_sha256": _record_hash(manifest),
        "source_search_sha256": _record_hash(search),
        "source_final_sha256": _record_hash(final),
    }
    for name, value in expected.items():
        if record[name] != value:
            raise ValueError(f"Model link {name} does not match its saved source.")


def build_model_link(
    model_id: str,
    search_id: str,
    *,
    model_store: LocalModelStore,
    search_store: LocalSearchStore,
    final_store: LocalSearchStore,
) -> dict:
    """Describe a trusted export using hashes of its saved sources."""
    manifest = model_store.inspect(model_id)
    search = search_store.load(search_id)
    final = final_store.load(search_id)
    validate_final_evaluation_record(final, search)

    record = {
        "schema_version": "1.0",
        "model_id": manifest["model_id"],
        "search_id": search["search_id"],
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "pipeline_sha256": manifest["pipeline_sha256"],
        "model_manifest_sha256": _record_hash(manifest),
        "source_search_sha256": _record_hash(search),
        "source_final_sha256": _record_hash(final),
    }
    validate_model_link(
        record,
        model_store=model_store,
        search_store=search_store,
        final_store=final_store,
    )
    return record


def save_model_link(
    record: dict,
    *,
    model_store: LocalModelStore,
    search_store: LocalSearchStore,
    final_store: LocalSearchStore,
    link_store: LocalSearchStore,
) -> Path:
    """Recheck all sources and save one immutable link per search."""
    validate_model_link(
        record,
        model_store=model_store,
        search_store=search_store,
        final_store=final_store,
    )
    return link_store.save(record)
