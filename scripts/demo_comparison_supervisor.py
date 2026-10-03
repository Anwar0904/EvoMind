import argparse
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.comparison_supervisor import run_comparison_supervisor
from backend.ai.ollama import OllamaClient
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
    client = OllamaClient(
        model=args.model,
        timeout_seconds=args.timeout,
    )

    print("Model requested:", args.model, flush=True)
    print("Development rows:", len(X), flush=True)
    print("Reserved test rows:", len(X_test), flush=True)
    output = run_comparison_supervisor(
        X,
        y,
        reference,
        client,
        assessment_store=LocalMemoryStore(ROOT / "artifacts/memory/assessments"),
        comparison_store=LocalMemoryStore(ROOT / "artifacts/memory/comparisons"),
        dataset_version_id="sklearn-breast-cancer-development-v1",
        evaluation_protocol_id="stratified-holdout-20pct-seed42-v1",
        objective=(
            "Improve validation macro F1. Propose exactly one hypothesis "
            "with a concise rationale and one evaluation limitation."
        ),
        validation_fraction=0.2,
        random_seed=42,
        max_evaluations=6,
        max_hypotheses=1,
        timeout_seconds=30,
        research_timeout_seconds=args.timeout,
        minimum_absolute_delta=0.01,
    )

    record = output["comparison_record"]
    result = record["result"]
    review = output["critic_review"]
    assert output["promotion_allowed"] is False
    assert review["promotion_allowed"] is False
    assert result["attempted_evaluations"] <= 6

    print("Supervisor status:", output["status"])
    print("Assessment memory:", output["assessment_memory"]["memory_source"])
    print("Comparison record ID:", record["record_id"])
    print("Saved comparison:", output["saved_comparison_path"])
    print("Research:", json.dumps(output["research"], indent=2))
    print("Attempted evaluations:", result["attempted_evaluations"])
    print("Completed evaluations:", result["completed_evaluations"])
    print("Failed evaluations:", result["failed_evaluations"])
    for entry in review["reviews"]:
        print("\nComparison:", entry["comparison"])
        print("Critic outcome:", entry["outcome"])
        print("Measured macro F1 delta:", entry["f1_macro_delta"])
        print("Reason:", entry["reason"])
    print("Promotion allowed:", output["promotion_allowed"])
    print("PASS: Supervisor completed persistence verification and Critic review")
    print("Reserved test rows were not assessed or used for comparisons.")
    print("Research narrative requires factual review; generalization is not established.")


if __name__ == "__main__":
    main()
