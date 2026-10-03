import argparse
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.critic import critique_comparison_record
from backend.agents.critic_guided_search import run_critic_guided_population_search
from backend.memory.comparison_records import load_comparison_record
from backend.memory.storage import LocalMemoryStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-id", required=True)
    args = parser.parse_args()

    dataset = load_breast_cancer(as_frame=True)
    X, X_test, y, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42,
        stratify=dataset.target,
    )
    assert set(X.index).isdisjoint(X_test.index)

    record = load_comparison_record(
        args.record_id,
        LocalMemoryStore(ROOT / "artifacts/memory/comparisons"),
    )
    review = critique_comparison_record(record)
    output = run_critic_guided_population_search(
        record,
        review,
        X,
        y,
        assessment_store=LocalMemoryStore(ROOT / "artifacts/memory/assessments"),
        offspring_per_parent=1,
        survivor_count=1,
        max_generations=2,
        max_evaluations=6,
        timeout_seconds=30,
        search_timeout_seconds=120,
    )

    response = output["assessed_search"]
    result = response["search_result"]
    assert result["total_evaluations"] <= 6
    assert len(result["history"]) <= 2
    assert output["promotion_allowed"] is False

    print("Source comparison:", output["source_comparison"]["record_id"])
    print("Selected search parents:", len(output["initial_parents"]))
    print("Parent models:", [
        parent["model"]["name"] for parent in output["initial_parents"]
    ])
    print("Assessment memory:", response["assessment_memory"]["memory_source"])
    print("Completed generations:", len(result["history"]))
    print("Search evaluations:", result["total_evaluations"])
    print("Stop reason:", result["stop_reason"])
    print("Best validation macro F1:",
          result["survivors"][0]["metrics"]["f1_macro"])
    print("Reserved test rows:", len(X_test))
    print("Promotion allowed:", output["promotion_allowed"])
    print("PASS: verified Critic feedback supplied parents for bounded real search")
    print("Reserved test rows were not assessed or used for search.")
    print("No LLM request was made; search results were not persisted by this demo.")


if __name__ == "__main__":
    main()
