import json
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.assessed_search import run_assessed_population_search
from backend.agents.assessment_memory import assess_with_memory
from backend.evolution.checkpoint_provenance import (
    latest_search_checkpoint,
    load_search_checkpoint,
    save_search_checkpoint,
)
from backend.evolution.checkpoint_storage import LocalCheckpointStore
from backend.evolution.checkpoints import build_search_checkpoint
from backend.memory.assessment_records import memory_record_hash
from backend.memory.storage import LocalMemoryStore


ROOT = Path(__file__).resolve().parents[1]


class DemoInterrupted(RuntimeError):
    pass


def main():
    dataset = load_breast_cancer(as_frame=True)
    X, X_test, y, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42,
        stratify=dataset.target,
    )
    if not X.index.intersection(X_test.index).empty:
        raise RuntimeError("Development and reserved test rows overlap.")

    assessments = LocalMemoryStore(ROOT / "artifacts/memory/assessments")
    checkpoints = LocalCheckpointStore(ROOT / "artifacts/checkpoints")
    context = {
        "dataset_version_id": "sklearn-breast-cancer-memory-development-v1",
        "evaluation_protocol_id": "stratified-holdout-20pct-seed42-v1",
        "validation_fraction": 0.2,
        "random_seed": 42,
    }
    memory = assess_with_memory(X, y, assessments, **context)
    source = memory["assessment_record"]
    reference = {
        "record_id": source["record_id"],
        "sha256": memory_record_hash(source),
    }
    recommendations = memory["assessment"]["feature_recommendations"]
    controls = {
        "offspring_per_parent": 2,
        "survivor_count": 2,
        "max_generations": 2,
        "timeout_seconds": 30,
        "max_evaluations": 6,
        "search_timeout_seconds": 120,
    }
    configuration = {
        **controls,
        "validation_fraction": context["validation_fraction"],
        "random_seed": context["random_seed"],
        "numeric_columns": list(recommendations["numeric_columns"]),
        "categorical_columns": list(recommendations["categorical_columns"]),
        "data_fingerprints": {
            "development": deepcopy(source["data_fingerprint"]),
        },
    }
    search_id = str(uuid4())
    parent = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json")
        .read_text(encoding="utf-8")
    )
    saved_paths = []

    def save_completed(state):
        checkpoint = build_search_checkpoint(
            state,
            search_id=search_id,
            dataset_version_id=context["dataset_version_id"],
            evaluation_protocol_id=context["evaluation_protocol_id"],
            configuration=configuration,
            assessment_reference=reference,
        )
        path = save_search_checkpoint(
            checkpoint, checkpoints, assessment_store=assessments
        )
        saved_paths.append(path)
        print("Saved linked generation:", state["completed_generations"])
        return checkpoint

    def interrupt_after_first(state):
        save_completed(state)
        raise DemoInterrupted("Stopped after the first completed checkpoint.")

    try:
        run_assessed_population_search(
            [parent], X, y,
            **controls,
            **context,
            assessment_store=assessments,
            on_checkpoint=interrupt_after_first,
        )
    except DemoInterrupted:
        print("Demo interrupted after generation 1.")
    else:
        raise RuntimeError("The demonstration did not interrupt.")

    first = latest_search_checkpoint(
        search_id, checkpoints, assessment_store=assessments
    )
    first_bytes = saved_paths[0].read_bytes()
    response = run_assessed_population_search(
        [parent], X, y,
        **controls,
        **context,
        assessment_store=assessments,
        resume_checkpoint=first,
        on_checkpoint=save_completed,
    )
    latest = latest_search_checkpoint(
        search_id, checkpoints, assessment_store=assessments
    )
    original = load_search_checkpoint(
        search_id, 1, checkpoints, assessment_store=assessments
    )
    if original != first or saved_paths[0].read_bytes() != first_bytes:
        raise RuntimeError("The original checkpoint changed.")
    if latest["assessment_reference"] != reference:
        raise RuntimeError("Assessment provenance changed on resume.")
    if latest["state"]["completed_generations"] != 2:
        raise RuntimeError("The resumed search did not complete generation 2.")

    result = response["search_result"]
    print("Search ID:", search_id)
    print("Assessment ID:", reference["record_id"])
    print("Completed generations:", len(result["history"]))
    print("Total evaluations:", result["total_evaluations"])
    print("New evaluations:",
          result["total_evaluations"] - first["state"]["total_evaluations"])
    print("Reserved test rows:", len(X_test))
    print("PASS: real checkpoint resume preserved verified assessment provenance")


if __name__ == "__main__":
    main()
