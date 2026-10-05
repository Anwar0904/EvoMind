import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from backend.agents.assessed_search import run_assessed_population_search
from backend.evaluation.test_partition import reserve_classification_test_set


ROOT = Path(__file__).resolve().parents[1]


def main():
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

    output = run_assessed_population_search(
        [parent],
        partition.X_development,
        partition.y_development,
        offspring_per_parent=2,
        survivor_count=2,
        max_generations=2,
        timeout_seconds=30,
        validation_fraction=0.2,
        random_seed=42,
        max_evaluations=6,
        search_timeout_seconds=120,
    )

    assessment = output["assessment"]
    result = output["search_result"]

    assert assessment["status"] == "eligible_for_search"
    assert assessment["profile"]["row_count"] == len(
        partition.X_development
    )
    assert partition.X_development.index.intersection(
        partition.X_test.index
    ).empty
    assert 0 < result["total_evaluations"] <= 6

    print("Assessment:", assessment["status"])
    print("Development rows:", len(partition.X_development))
    print("Reserved test rows:", len(partition.X_test))
    print("Search evaluations:", result["total_evaluations"])
    print("Stop reason:", result["stop_reason"])
    print(
        "Best validation macro F1:",
        result["survivors"][0]["metrics"]["f1_macro"],
    )
    print("PASS: real assessed search used development rows only")


if __name__ == "__main__":
    main()
