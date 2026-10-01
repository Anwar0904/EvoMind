import argparse
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from backend.evaluation.test_partition import reserve_classification_test_set
from backend.evolution.checkpoints import build_search_checkpoint
from backend.evolution.checkpoint_storage import LocalCheckpointStore
from backend.evolution.resume import REQUIRED_SETTINGS, OPTIONAL_SETTINGS
from backend.evolution.search import run_population_search


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("search_id")
    args = parser.parse_args()

    store = LocalCheckpointStore(ROOT / "artifacts/checkpoints")
    checkpoint = store.latest(args.search_id)
    original_generation = checkpoint["state"]["completed_generations"]
    original_evaluations = checkpoint["state"]["total_evaluations"]
    original = store.load(args.search_id, original_generation)

    dataset = load_breast_cancer(as_frame=True)
    partition = reserve_classification_test_set(
        dataset.data,
        dataset.target,
        test_fraction=0.2,
        random_seed=42,
    )
    configuration = checkpoint["configuration"]
    options = {
        name: configuration[name]
        for name in REQUIRED_SETTINGS
    }
    options.update({
        name: configuration[name]
        for name in OPTIONAL_SETTINGS
        if name in configuration
    })

    def save_progress(state):
        record = build_search_checkpoint(
            state,
            search_id=checkpoint["search_id"],
            dataset_version_id=checkpoint["dataset_version_id"],
            evaluation_protocol_id=checkpoint["evaluation_protocol_id"],
            configuration=configuration,
        )
        path = store.save(record)
        print("Saved resumed generation:", state["completed_generations"])
        print("Checkpoint:", path)

    print("Starting from generation:", original_generation)
    print("Previously consumed evaluations:", original_evaluations)

    result = run_population_search(
        checkpoint["state"]["history"][0]["parents"],
        partition.X_development,
        partition.y_development,
        resume_checkpoint=checkpoint,
        on_checkpoint=save_progress,
        **options,
    )

    fresh = LocalCheckpointStore(ROOT / "artifacts/checkpoints")
    latest = fresh.latest(args.search_id)
    assert fresh.load(args.search_id, original_generation) == original
    assert latest["state"]["history"] == result["history"]
    assert latest["state"]["total_evaluations"] == result["total_evaluations"]

    print("Completed generations:", len(result["history"]))
    print("Total evaluations:", result["total_evaluations"])
    print(
        "New evaluations:",
        result["total_evaluations"] - original_evaluations,
    )
    print("Stop reason:", result["stop_reason"])
    print("PASS: real search resumed and preserved its original checkpoint")


if __name__ == "__main__":
    main()
