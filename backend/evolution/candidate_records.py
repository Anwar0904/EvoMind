"""Independent, content-addressed records for candidate-selection searches."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from uuid import UUID, uuid4

from backend.evolution.candidate_search import validate_candidate_selection_result
from backend.evolution.environment import current_search_environment
from backend.evolution.search_space import validate_classification_search_space
from backend.experiments.provenance import collect_code_provenance
from backend.memory.assessment_records import memory_record_hash

VERSION = "candidate-selection-record/1.0"
HEX = re.compile(r"[0-9a-f]{64}")
CONTEXT_KEYS = {
    "started_at", "dataset", "protocol", "provider",
    "environment", "code_provenance",
}
RECORD_KEYS = {
    "schema_version", "record_id", "created_at", "context",
    "search_space", "result", "record_sha256",
}


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError("Timestamp must be a string.")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone.")
    return stamp


def _context(value):
    if not isinstance(value, dict) or set(value) != CONTEXT_KEYS:
        raise ValueError("Context fields differ from the record format.")
    memory_record_hash(value)
    _timestamp(value["started_at"])

    dataset = value["dataset"]
    if not isinstance(dataset, dict) or set(dataset) != {
        "version_id", "content_sha256", "partitions_sha256"
    }:
        raise ValueError("Dataset needs a version and content/partition hashes.")

    if not isinstance(dataset["version_id"], str) or not dataset["version_id"].strip():
        raise ValueError("Dataset version must be nonempty.")

    for field in ("content_sha256", "partitions_sha256"):
        if (
            not isinstance(dataset[field], str)
            or HEX.fullmatch(dataset[field]) is None
        ):
            raise ValueError("Dataset hashes must be lowercase SHA-256 strings.")

    for field in ("protocol", "provider", "environment", "code_provenance"):
        if not isinstance(value[field], dict) or not value[field]:
            raise ValueError(f"{field} must be a nonempty dictionary.")

    provider = value["provider"]
    if set(provider) != {"name", "model", "settings"}:
        raise ValueError("Provider needs name, model, and public settings.")
    if any(
        not isinstance(provider[key], str) or not provider[key].strip()
        for key in ("name", "model")
    ):
        raise ValueError("Provider name/model must be nonempty strings.")
    if not isinstance(provider["settings"], dict):
        raise ValueError("Provider settings must be a dictionary.")


def capture_candidate_run_context(*, dataset, protocol, provider):
    """Call before a run; supply actual data/partition hashes and public settings."""
    context = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "dataset": deepcopy(dataset),
        "protocol": deepcopy(protocol),
        "provider": deepcopy(provider),
        "environment": current_search_environment(),
        "code_provenance": collect_code_provenance(),
    }
    _context(context)
    return context


def build_candidate_search_record(result, space, *, context):
    record = {
        "schema_version": VERSION,
        "record_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "context": deepcopy(context),
        "search_space": validate_classification_search_space(space),
        "result": deepcopy(result),
    }
    record["record_sha256"] = memory_record_hash(record)
    validate_candidate_search_record(record)
    return record


def validate_candidate_search_record(record):
    if not isinstance(record, dict) or set(record) != RECORD_KEYS:
        raise ValueError("Record fields differ from the record format.")

    source = deepcopy(record)
    digest = source.pop("record_sha256")
    if (
        not isinstance(digest, str)
        or HEX.fullmatch(digest) is None
        or digest != memory_record_hash(source)
    ):
        raise ValueError("Record hash mismatch.")

    if record["schema_version"] != VERSION:
        raise ValueError("Unsupported candidate record version.")
    if not isinstance(record["record_id"], str):
        raise ValueError("Record ID must be a UUID string.")
    UUID(record["record_id"])

    _context(record["context"])
    if _timestamp(record["created_at"]) < _timestamp(record["context"]["started_at"]):
        raise ValueError("Record predates the captured context.")

    if record["result"].get("schema_version") == "random-candidate-search/1.0":
        from backend.evolution.random_candidate_search import validate_random_candidate_selection_result
        validate_random_candidate_selection_result(record["result"], record["search_space"])
    else:
        validate_candidate_selection_result(record["result"], record["search_space"])


def save_candidate_search_record(record, root):
    """Create once; refuse replacement, including an identical existing record."""
    source = deepcopy(record)
    validate_candidate_search_record(source)
    content = json.dumps(
        source, sort_keys=True, ensure_ascii=False,
        allow_nan=False, indent=2,
    ) + "\n"

    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (source["record_sha256"] + ".json")

    # Exclusive creation never overwrites. A crash may leave an incomplete file;
    # the loader will reject it rather than treat it as a completed record.
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)
    return path


def load_candidate_search_record(root, digest):
    if not isinstance(digest, str) or HEX.fullmatch(digest) is None:
        raise ValueError("Record digest must be a lowercase SHA-256 string.")

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key in stored record.")
            result[key] = value
        return result

    path = Path(root) / (digest + ".json")
    with path.open(encoding="utf-8") as handle:
        record = json.load(handle, object_pairs_hook=unique_keys)

    validate_candidate_search_record(record)
    if record["record_sha256"] != digest:
        raise ValueError("Stored record does not match its filename.")
    return record
