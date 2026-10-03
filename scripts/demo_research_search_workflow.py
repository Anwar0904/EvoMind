import argparse
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.research_search_workflow import run_research_search_workflow
from backend.ai.ollama import OllamaClient
from backend.evolution.storage import LocalSearchStore
from backend.memory.storage import LocalMemoryStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--timeout", type=float, default=300)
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
    reference = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text(
            encoding="utf-8"
        )
    )
    client = OllamaClient(model=args.model, timeout_seconds=args.timeout)

    print("Model requested:", args.model, flush=True)
    print("Development rows:", len(X), flush=True)
    print("Reserved test rows:", len(X_test), flush=True)
    output = run_research_search_workflow(
        X,
        y,
        reference,
        client,
        assessment_store=LocalMemoryStore(ROOT / "artifacts/memory/assessments"),
        comparison_store=LocalMemoryStore(ROOT / "artifacts/memory/comparisons"),
        search_store=LocalSearchStore(ROOT / "artifacts/searches"),
        dataset_version_id="sklearn-breast-cancer-development-v1",
        evaluation_protocol_id="stratified-holdout-20pct-seed42-v1",
        total_max_evaluations=8,
        comparison_max_evaluations=2,
        search_max_evaluations=6,
        max_hypotheses=1,
        offspring_per_parent=1,
        survivor_count=1,
        max_generations=2,
        timeout_seconds=30,
        search_timeout_seconds=120,
        research_timeout_seconds=args.timeout,
        objective=(
            "Improve validation macro F1. Propose exactly one hypothesis "
            "with a concise rationale and one evaluation limitation. "
            "Evidence IDs cite facts and do not select feature columns."
        ),
    )

    cycle = output["comparison_cycle"]
    print("Comparison ID:", cycle["comparison_record"]["record_id"])
    for entry in cycle["critic_review"]["reviews"]:
        print("Comparison:", entry["comparison"])
        print("Critic outcome:", entry["outcome"])
    print("Workflow status:", output["status"])
    print("Stop reason:", output["stop_reason"])
    print("Total evaluations:", output["total_evaluations"])
    print("Total evaluation budget:", output["total_max_evaluations"])

    if output["search_record"] is not None:
        record = output["search_record"]
        print("Search ID:", record["search_id"])
        print("Saved search:", output["saved_search_path"])
        print("Completed generations:", len(record["result"]["history"]))
        print("Best validation macro F1:",
              record["result"]["survivors"][0]["metrics"]["f1_macro"])
        print("PASS: comparison-to-search workflow saved and verified its search")
    else:
        assert output["stop_reason"] == "no_conclusive_comparison"
        print("PASS: inconclusive comparison stopped the workflow before search")

    assert output["total_evaluations"] <= 8
    assert output["promotion_allowed"] is False
    print("Promotion allowed:", output["promotion_allowed"])
    print("Reserved test rows were not assessed or used for execution.")
    print("Research narrative requires review; generalization is not established.")


if __name__ == "__main__":
    main()
