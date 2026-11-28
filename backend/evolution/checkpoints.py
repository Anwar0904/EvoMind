import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid5

from jsonschema import Draft202012Validator, FormatChecker

from backend.evolution.lineage import pipeline_id
from backend.evolution.records import validate_search_record


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "search-checkpoint.v1.schema.json"
)
VALIDATOR = Draft202012Validator(
    json.loads(SCHEMA_PATH.read_text(encoding="utf-8")),
    format_checker=FormatChecker(),
)


def checkpoint_identity(search_id: str, generation: int) -> str:
    """Give each search generation one stable checkpoint identity."""
    if not isinstance(search_id, str):
        raise ValueError("search_id must be a UUID string.")
    try:
        identity = UUID(search_id)
    except ValueError as exc:
        raise ValueError("search_id must be a valid UUID.") from exc
    if (
        isinstance(generation, bool)
        or not isinstance(generation, int)
        or generation < 1
    ):
        raise ValueError("generation must be a positive integer.")
    return str(uuid5(identity, f"generation:{generation}"))


def validate_search_checkpoint(record: dict) -> None:
    """Validate completed progress without claiming search completion."""
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint must contain finite JSON values.") from exc

    errors = list(VALIDATOR.iter_errors(record))
    if errors:
        raise ValueError(f"Invalid checkpoint: {errors[0].message}")

    state = record["state"]
    generation_count = state["completed_generations"]
    expected_id = checkpoint_identity(record["search_id"], generation_count)
    if record["checkpoint_id"] != expected_id:
        raise ValueError("Checkpoint identity does not match its generation.")

    try:
        created = datetime.fromisoformat(
            record["created_at"].replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise ValueError("Checkpoint timestamp is invalid.") from exc
    if created.utcoffset() is None:
        raise ValueError("Checkpoint timestamp must include a timezone.")

    history = state["history"]
    if len(history) != generation_count:
        raise ValueError("Completed generation count does not match history.")
    if not state["survivors"]:
        raise ValueError("A completed checkpoint requires eligible survivors.")
    expected_parents = [
        entry["pipeline"] for entry in state["survivors"]
    ]
    if state["next_parents"] != expected_parents:
        raise ValueError("Next parents do not match checkpoint survivors.")

    # Reuse history and survivor validation through an internal view.
    # This view is never saved as a terminal search result.
    validate_search_record({
        "schema_version": "1.0",
        "search_id": record["search_id"],
        "created_at": record["created_at"],
        "dataset_version_id": record["dataset_version_id"],
        "evaluation_protocol_id": record["evaluation_protocol_id"],
        "configuration": record["configuration"],
        "result": {
            **(
                {} if "search_space" not in state
                else {"search_space": deepcopy(state["search_space"])}
            ),
            **(
                {} if "llm_scheduling" not in state
                else {"llm_scheduling": state["llm_scheduling"]}
            ),
            **(
                {} if "llm_feedback_format" not in state
                else {"llm_feedback_format": state["llm_feedback_format"]}
            ),
            **({} if "selection_metric" not in state else {"selection_metric": state["selection_metric"]}),
            "best_pipeline": state["survivors"][0]["pipeline"],
            "survivors": state["survivors"],
            "history": history,
            "total_evaluations": state["total_evaluations"],
            "stop_reason": "max_generations",
            "duration_seconds": state["duration_seconds"],
        },
    })

    expected_measured = {}
    expected_failed = {}
    previous_survivors = None
    for generation in history:
        if "lineage" not in generation or "candidate_pipelines" not in generation:
            raise ValueError("Checkpoint generations require lineage.")
        if previous_survivors is not None:
            parents = [entry["pipeline"] for entry in previous_survivors]
            if generation["parents"] != parents:
                raise ValueError("Generation parents do not match prior survivors.")

        before = len(expected_measured) + len(expected_failed)
        for field, cache in (
            ("ranked", expected_measured),
            ("failures", expected_failed),
        ):
            for entry in generation["population"][field]:
                key = pipeline_id(entry["pipeline"])
                if key in cache and cache[key] != entry:
                    raise ValueError("Cached evaluation changed across history.")
                cache[key] = entry

        if expected_measured.keys() & expected_failed.keys():
            raise ValueError("A pipeline cannot be both measured and failed.")
        after = len(expected_measured) + len(expected_failed)
        if after - before != generation["new_evaluations"]:
            raise ValueError("New evaluation count does not match recorded results.")
        previous_survivors = generation["survivors"]

    for field, expected in (
        ("measured", expected_measured),
        ("failed", expected_failed),
    ):
        actual = {
            pipeline_id(entry["pipeline"]): entry
            for entry in state[field]
        }
        if len(actual) != len(state[field]) or actual != expected:
            raise ValueError(f"Checkpoint {field} cache does not match history.")


def build_search_checkpoint(
    state: dict,
    *,
    search_id: str,
    dataset_version_id: str,
    evaluation_protocol_id: str,
    configuration: dict,
    assessment_reference: dict | None = None,
) -> dict:
    """Build an independent record for one completed generation."""
    if not isinstance(state, dict):
        raise ValueError("Checkpoint state must be a dictionary.")
    checkpoint_id = checkpoint_identity(
        search_id, state.get("completed_generations")
    )
    configuration = deepcopy(configuration)
    if "selection_metric" in state:
        configuration.setdefault("selection_metric", state["selection_metric"])
    if "llm_feedback_format" in state:
        configuration.setdefault("llm_feedback_format", state["llm_feedback_format"])
    if "llm_scheduling" in state:
        configuration.setdefault("llm_scheduling", state["llm_scheduling"])
    if "search_space" in state:
        configuration.setdefault("search_space", deepcopy(state["search_space"]))
    record = {
        "schema_version": "1.0",
        "checkpoint_id": checkpoint_id,
        "search_id": str(UUID(search_id)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version_id": dataset_version_id,
        "evaluation_protocol_id": evaluation_protocol_id,
        "configuration": deepcopy(configuration),
        "state": deepcopy(state),
    }
    if assessment_reference is not None:
        record["assessment_reference"] = deepcopy(assessment_reference)
    validate_search_checkpoint(record)
    return record
