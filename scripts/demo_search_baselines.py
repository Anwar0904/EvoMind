from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.data_scientist import assess_classification_dataset
from backend.evolution.random_search import run_random_search
from backend.evolution.search import run_population_search


ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = load_breast_cancer(as_frame=True)
    X, X_test, y, y_test = train_test_split(
        dataset.data, dataset.target,
        test_size=0.2, random_state=42, stratify=dataset.target,
    )
    assert set(X.index).isdisjoint(X_test.index)
    reference = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text(
            encoding="utf-8"
        )
    )
    reference["model"]["hyperparameters"]["max_iter"] = 5000
    assessment = assess_classification_dataset(
        X, y, validation_fraction=0.2, random_seed=42
    )
    assert assessment["status"] == "eligible_for_search"
    controls = {
        "numeric_columns": list(X.columns),
        "categorical_columns": [],
        "validation_fraction": 0.2,
        "random_seed": 42,
        "timeout_seconds": 30,
        "max_evaluations": 8,
        "search_timeout_seconds": 120,
    }

    random_result = run_random_search(
        deepcopy(reference), X.copy(deep=True), y.copy(deep=True),
        sampling_seed=42, **controls,
    )
    evolutionary_result = run_population_search(
        [deepcopy(reference)], X.copy(deep=True), y.copy(deep=True),
        offspring_per_parent=2,
        survivor_count=2,
        max_generations=10,
        llm_client=None,
        **controls,
    )
    assert random_result["total_evaluations"] <= 8
    assert evolutionary_result["total_evaluations"] <= 8
    report = {
        "schema_version": "1.0",
        "study": "random_vs_mutation_only_search",
        "reference_pipeline": deepcopy(reference),
        "controls": deepcopy(controls),
        "random_search": random_result,
        "evolutionary_search": evolutionary_result,
        "promotion_allowed": False,
        "limitations": [
            "This is one dataset, development split, and search seed.",
            "Budgets are equal caps; actual evaluation counts can differ.",
            "Evolutionary generations can reuse cached evaluations.",
            "Wall-time limits can affect how much of each budget is used.",
            "This comparison does not establish a statistically superior strategy.",
        ],
    }
    destination = (
        ROOT / "artifacts" / "evaluations" / "search_baselines"
        / f"{uuid4()}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    assert json.loads(destination.read_text(encoding="utf-8")) == report

    random_score = (
        random_result["best_metrics"]["f1_macro"]
        if random_result["best_metrics"] else None
    )
    survivors = evolutionary_result["survivors"]
    evolutionary_score = (
        survivors[0]["metrics"]["f1_macro"] if survivors else None
    )
    print("Development rows:", len(X))
    print("Evaluation cap per strategy:", controls["max_evaluations"])
    print("Random evaluations:", random_result["total_evaluations"])
    print("Random stop reason:", random_result["stop_reason"])
    print("Random best validation macro F1:", random_score)
    print("Evolutionary evaluations:", evolutionary_result["total_evaluations"])
    print("Evolutionary stop reason:", evolutionary_result["stop_reason"])
    print("Evolutionary best validation macro F1:", evolutionary_score)
    print("Saved comparison:", destination)
    print("Reserved test rows:", len(X_test))
    print("PASS: both strategies respected their caps and JSON readback matched")
    print("No LLM request or model promotion was performed.")


if __name__ == "__main__":
    main()
