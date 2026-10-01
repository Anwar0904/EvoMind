import argparse
import json
from pathlib import Path
from uuid import uuid4

from sklearn.datasets import load_breast_cancer

from backend.evaluation.provenance import fingerprint_partitions
from backend.evaluation.test_partition import reserve_classification_test_set
from backend.evolution.checkpoints import build_search_checkpoint
from backend.evolution.checkpoint_storage import LocalCheckpointStore
from backend.evolution.search import run_population_search


ROOT = Path(__file__).resolve().parents[1]


class DemoInterruption(RuntimeError):
    """Deliberately stop after saving completed progress."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interrupt-after-first", action="store_true")
    args = parser.parse_args()

    dataset = load_breast_cancer(as_frame=True)
    partition = reserve_classification_test_set(
        dataset.data,
        dataset.target,
        test_fraction=0.2,
        random_seed=42,
    )
    parent = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text()
    )
    search_id = str(uuid4())
    store = LocalCheckpointStore(ROOT / "artifacts/checkpoints")
    options = {
        "offspring_per_parent": 2,
        "survivor_count": 2,
        "max_generations": 2,
        "numeric_columns": list(partition.X_development.columns),
        "categorical_columns": [],
        "validation_fraction": 0.2,
        "random_seed": 42,
        "timeout_seconds": 30,
        "max_evaluations": 6,
        "search_timeout_seconds": 120,
    }
    configuration = {
        **options,
        "data_fingerprints": fingerprint_partitions(partition),
    }

    def save_progress(state):
        record = build_search_checkpoint(
            state,
            search_id=search_id,
            dataset_version_id="breast-cancer-development-demo-v1",
            evaluation_protocol_id="development-holdout-20pct-seed42-v1",
            configuration=configuration,
        )
        path = store.save(record)
        print("Saved generation:", state["completed_generations"])
        print("Checkpoint:", path)
        if args.interrupt_after_first:
            raise DemoInterruption("Demo stopped after its first checkpoint.")

    try:
        result = run_population_search(
            [parent],
            partition.X_development,
            partition.y_development,
            on_checkpoint=save_progress,
            **options,
        )
    except DemoInterruption as exc:
        print(exc)
        result = None

    fresh_store = LocalCheckpointStore(ROOT / "artifacts/checkpoints")
    recovered = fresh_store.latest(search_id)
    state = recovered["state"]

    if result is not None:
        assert state["history"] == result["history"]
        assert state["total_evaluations"] == result["total_evaluations"]
    else:
        assert state["completed_generations"] == 1

    print("Search ID:", search_id)
    print("Recovered generations:", state["completed_generations"])
    print("Recovered evaluations:", state["total_evaluations"])
    print("PASS: completed progress read back from checkpoint storage")


if __name__ == "__main__":
    main()
