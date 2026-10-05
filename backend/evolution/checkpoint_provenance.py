from copy import deepcopy

from backend.evolution.checkpoints import validate_search_checkpoint
from backend.evolution.checkpoint_storage import LocalCheckpointStore
from backend.evolution.records import (
    build_search_record,
    validate_search_assessment,
)
from backend.memory.assessment_records import memory_record_hash
from backend.memory.storage import LocalMemoryStore


def validate_checkpoint_assessment(
    checkpoint: dict,
    assessment_store: LocalMemoryStore,
) -> dict:
    """Verify a checkpoint's assessment link and saved context."""
    validate_search_checkpoint(checkpoint)
    reference = checkpoint.get("assessment_reference")
    if reference is None:
        raise ValueError("Checkpoint has no assessment_reference.")

    state = checkpoint["state"]
    search_record = build_search_record(
        {
            "best_pipeline": deepcopy(state["survivors"][0]["pipeline"]),
            "survivors": deepcopy(state["survivors"]),
            "history": deepcopy(state["history"]),
            "total_evaluations": state["total_evaluations"],
            "stop_reason": "max_generations",
            "duration_seconds": state["duration_seconds"],
        },
        dataset_version_id=checkpoint["dataset_version_id"],
        evaluation_protocol_id=checkpoint["evaluation_protocol_id"],
        configuration=checkpoint["configuration"],
        search_id=checkpoint["search_id"],
        assessment_reference=reference,
    )
    source = validate_search_assessment(search_record, assessment_store)
    if memory_record_hash(state.get("environment")) != memory_record_hash(
        source["environment"]
    ):
        raise ValueError("Checkpoint environment differs from its assessment.")
    return deepcopy(source)


def _verify_optional_assessment(
    checkpoint: dict,
    assessment_store: LocalMemoryStore | None,
) -> None:
    validate_search_checkpoint(checkpoint)
    if "assessment_reference" in checkpoint:
        if assessment_store is None:
            raise ValueError("Linked checkpoints require an assessment_store.")
        validate_checkpoint_assessment(checkpoint, assessment_store)


def save_search_checkpoint(
    checkpoint: dict,
    store: LocalCheckpointStore,
    *,
    assessment_store: LocalMemoryStore | None = None,
):
    """Verify any linked source before publishing a checkpoint."""
    snapshot = deepcopy(checkpoint)
    _verify_optional_assessment(snapshot, assessment_store)
    return store.save(snapshot)


def load_search_checkpoint(
    search_id: str,
    generation: int,
    store: LocalCheckpointStore,
    *,
    assessment_store: LocalMemoryStore | None = None,
) -> dict:
    """Read a checkpoint and verify any linked assessment."""
    checkpoint = store.load(search_id, generation)
    _verify_optional_assessment(checkpoint, assessment_store)
    return checkpoint


def latest_search_checkpoint(
    search_id: str,
    store: LocalCheckpointStore,
    *,
    assessment_store: LocalMemoryStore | None = None,
) -> dict:
    """Verify the latest completed checkpoint and its linked source."""
    checkpoint = store.latest(search_id)
    _verify_optional_assessment(checkpoint, assessment_store)
    return checkpoint
