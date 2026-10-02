import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from backend.evolution.records import build_search_record, save_search_record
from backend.evolution.search import run_population_search
from backend.evolution.storage import LocalSearchStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = load_breast_cancer(as_frame=True)
    parent = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text()
    )
    forest = json.loads(
        (ROOT / "contracts/examples/pipeline.random-forest.v1.json").read_text()
    )
    configuration = {
        "offspring_per_parent": 2,
        "survivor_count": 2,
        "max_generations": 2,
        "numeric_columns": dataset.data.columns.tolist(),
        "categorical_columns": [],
        "validation_fraction": 0.2,
        "random_seed": 42,
        "timeout_seconds": 30,
        "crossover_per_pair": 2,
        "max_evaluations": 6,
        "search_timeout_seconds": 120,
    }

    result = run_population_search(
        [parent, forest], dataset.data, dataset.target, **configuration
    )
    entries = result["history"][0]["population"]["ranked"]
    evaluated_models = {entry["pipeline"]["model"]["name"] for entry in entries}
    if evaluated_models != {"logistic_regression", "random_forest"}:
        raise RuntimeError("Both model families must evaluate successfully.")

    for entry in entries:
        print(
            "Evaluated:", entry["pipeline"]["model"]["name"],
            "macro F1:", round(entry["metrics"]["f1_macro"], 4),
            "converged:", entry["converged"],
        )
    print("Selected model:", result["best_pipeline"]["model"]["name"])

    record = build_search_record(
        result,
        dataset_version_id="sklearn-breast-cancer-development-v1",
        evaluation_protocol_id="stratified-holdout-20pct-seed42-v1",
        configuration=configuration,
    )
    store = LocalSearchStore(ROOT / "artifacts/searches")
    path = save_search_record(record, store)
    loaded = store.load(record["search_id"])
    if loaded != record:
        raise RuntimeError("Saved search did not read back correctly.")

    print("Search ID:", record["search_id"])
    print("Stop reason:", result["stop_reason"])
    print("Evaluations:", result["total_evaluations"])
    print("Best macro F1:", result["survivors"][0]["metrics"]["f1_macro"])
    print("Saved record:", path)
    print("PASS: real search history saved and read back correctly")


if __name__ == "__main__":
    main()
