from backend.ml.selection_metrics import resolve_metric
from backend.evolution.lineage import pipeline_id, validate_generation_lineage

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from jsonschema import Draft202012Validator, FormatChecker

from backend.evolution.storage import LocalSearchStore
from backend.memory.assessment_records import (
    load_assessment_record,
    memory_record_hash,
)
from backend.memory.storage import LocalMemoryStore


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
    metric = resolve_metric("classification", result.get("selection_metric", "f1_macro"))
    if record["configuration"].get("selection_metric", "f1_macro") != metric:
        raise ValueError("Selection metric differs from configuration.")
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
        if metric != "f1_macro":
            ranked = generation["population"]["ranked"]
            expected = sorted(ranked, key=lambda e: e["metrics"][metric], reverse=True)
            eligible = [entry for entry in expected if entry["converged"] is True]
            if ranked != expected or survivors != eligible[:len(survivors)]:
                raise ValueError("Survivors differ from the selected-metric population ranking.")
        scores = [entry["metrics"][metric] for entry in survivors]
        if scores != sorted(scores, reverse=True):
            raise ValueError("Survivors must be ranked by the selected validation metric.")

    if result["total_evaluations"] != total:
        raise ValueError("Search evaluation total does not match history.")
    if result["survivors"] != history[-1]["survivors"]:
        raise ValueError("Final survivors do not match the last generation.")
    if result["best_pipeline"] != result["survivors"][0]["pipeline"]:
        raise ValueError("Best pipeline does not match the first survivor.")

    for generation in record["result"]["history"]:
        validate_generation_lineage(generation)

    _validate_recorded_search_space(record["configuration"], result)
    from backend.evolution.guidance_records import validate_guidance_history
    validate_guidance_history(record["configuration"], result)
    from backend.evolution.compact_feedback import validate_feedback_format_history
    validate_feedback_format_history(record["configuration"], result)


def build_search_record(
    result: dict,
    *,
    dataset_version_id: str,
    evaluation_protocol_id: str,
    configuration: dict,
    search_id: str | None = None,
    assessment_reference: dict | None = None,
) -> dict:
    """Build an independent, versioned snapshot of a returned search."""
    configuration = deepcopy(configuration)
    if "selection_metric" in result:
        configuration.setdefault("selection_metric", result["selection_metric"])
    if "llm_feedback_format" in result:
        configuration.setdefault("llm_feedback_format", result["llm_feedback_format"])
    if "llm_scheduling" in result:
        configuration.setdefault("llm_scheduling", result["llm_scheduling"])
    if "search_space" in result:
        configuration.setdefault("search_space", deepcopy(result["search_space"]))
    record = {
        "schema_version": "1.0",
        "search_id": str(uuid4()) if search_id is None else search_id,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_version_id": dataset_version_id,
        "evaluation_protocol_id": evaluation_protocol_id,
        "configuration": deepcopy(configuration),
        "result": deepcopy(result),
    }
    if assessment_reference is not None:
        record["assessment_reference"] = deepcopy(assessment_reference)
    validate_search_record(record)
    return record


def save_search_record(
    record: dict,
    store: LocalSearchStore,
    *,
    assessment_store: LocalMemoryStore | None = None,
) -> Path:
    """Validate a record and any assessment source before publication."""
    snapshot = deepcopy(record)
    validate_search_record(snapshot)
    if "assessment_reference" in snapshot:
        if assessment_store is None:
            raise ValueError("Linked searches require an assessment_store.")
        validate_search_assessment(snapshot, assessment_store)
    return store.save(snapshot)


def validate_search_assessment(
    record: dict,
    assessment_store: LocalMemoryStore,
) -> dict:
    """Verify the saved assessment supporting a linked search."""
    validate_search_record(record)
    reference = record.get("assessment_reference")
    if reference is None:
        raise ValueError("Search record has no assessment_reference.")

    source = load_assessment_record(reference["record_id"], assessment_store)
    if reference["sha256"] != memory_record_hash(source):
        raise ValueError("Search assessment source hash does not match.")

    assessment = source["assessment"]
    if assessment["status"] != "eligible_for_search":
        raise ValueError("Search source assessment must be eligible_for_search.")

    for name in ("dataset_version_id", "evaluation_protocol_id"):
        if record[name] != source[name]:
            raise ValueError(f"Search assessment metadata differs: {name}")

    configuration = record["configuration"]
    recommendations = assessment["feature_recommendations"]
    expected = {
        "numeric_columns": recommendations["numeric_columns"],
        "categorical_columns": recommendations["categorical_columns"],
        "validation_fraction": assessment["split_check"]["validation_fraction"],
        "random_seed": assessment["split_check"]["random_seed"],
    }
    for name, value in expected.items():
        if name not in configuration:
            raise ValueError(f"Linked search requires setting: {name}")
        if memory_record_hash({"value": configuration[name]}) != memory_record_hash(
            {"value": value}
        ):
            raise ValueError(f"Search assessment setting differs: {name}")

    fingerprints = configuration.get("data_fingerprints")
    if not isinstance(fingerprints, dict):
        raise ValueError("Linked search requires development fingerprint.")
    if memory_record_hash(
        {"value": fingerprints.get("development")}
    ) != memory_record_hash({"value": source["data_fingerprint"]}):
        raise ValueError("Search development fingerprint differs from assessment.")

    return deepcopy(source)


def build_assessed_search_record(
    response: dict,
    *,
    configuration: dict,
    assessment_store: LocalMemoryStore,
    search_id: str | None = None,
) -> dict:
    """Build a linked record from a memory-backed search response."""
    if not isinstance(response, dict):
        raise ValueError("Assessed search response must be a dictionary.")
    memory = response.get("assessment_memory")
    if not isinstance(memory, dict):
        raise ValueError("Search response requires assessment_memory.")
    if "record_id" not in memory or "sha256" not in memory:
        raise ValueError("Search response requires assessment identity and hash.")

    source = load_assessment_record(memory["record_id"], assessment_store)
    if memory["sha256"] != memory_record_hash(source):
        raise ValueError("Search response assessment hash does not match.")
    if memory_record_hash(response.get("assessment")) != memory_record_hash(
        source["assessment"]
    ):
        raise ValueError("Search response assessment differs from its source.")

    if not isinstance(configuration, dict):
        raise ValueError("Search configuration must be a dictionary.")
    saved_configuration = deepcopy(configuration)
    fingerprints = saved_configuration.setdefault("data_fingerprints", {})
    if not isinstance(fingerprints, dict):
        raise ValueError("data_fingerprints must be a dictionary.")
    if (
        "development" in fingerprints
        and memory_record_hash(fingerprints["development"])
        != memory_record_hash(source["data_fingerprint"])
    ):
        raise ValueError("Supplied development fingerprint differs from assessment.")
    fingerprints["development"] = deepcopy(source["data_fingerprint"])

    if "search_result" not in response:
        raise ValueError("Assessed search response requires search_result.")
    record = build_search_record(
        response["search_result"],
        dataset_version_id=source["dataset_version_id"],
        evaluation_protocol_id=source["evaluation_protocol_id"],
        configuration=saved_configuration,
        search_id=search_id,
        assessment_reference={
            "record_id": source["record_id"],
            "sha256": memory["sha256"],
        },
    )
    validate_search_assessment(record, assessment_store)
    return record


def load_search_record(
    search_id: str,
    store: LocalSearchStore,
    *,
    assessment_store: LocalMemoryStore | None = None,
) -> dict:
    """Load a validated search and verify any linked assessment."""
    record = store.load(search_id)
    validate_search_record(record)
    if "assessment_reference" in record:
        if assessment_store is None:
            raise ValueError("Linked searches require an assessment_store.")
        validate_search_assessment(record, assessment_store)
    return record


def _validate_recorded_search_space(configuration: dict, result: dict) -> None:
    """Verify that recorded configurations belong to the declared grid."""
    from backend.evolution.search_space import validate_classification_space_description

    declared = configuration.get("search_space")
    recorded = result.get("search_space")
    if declared is None and recorded is None:
        return
    if declared != recorded or declared is None:
        raise ValueError("Search-space configuration and result differ.")
    space = validate_classification_space_description(recorded)
    if result["history"][0]["parents"] != space["reference_pipelines"]:
        raise ValueError("Recorded initial parents differ from shared-space references.")
    allowed = {pipeline_id(item) for item in space["candidates"]}
    pipelines = [result["best_pipeline"]]
    pipelines.extend(entry["pipeline"] for entry in result["survivors"])
    for generation in result["history"]:
        pipelines.extend(generation["parents"])
        pipelines.extend(generation.get("candidate_pipelines", []))
        pipelines.extend(
            entry["pipeline"] for entry in generation["population"]["ranked"]
        )
        pipelines.extend(
            entry["pipeline"] for entry in generation["population"]["failures"]
        )
        pipelines.extend(entry["pipeline"] for entry in generation["survivors"])
    if any(pipeline_id(item) not in allowed for item in pipelines):
        raise ValueError("Recorded pipeline is outside the declared search space.")
