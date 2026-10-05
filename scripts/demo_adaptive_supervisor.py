import argparse
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.adaptive_supervisor import run_adaptive_supervisor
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

    print("Model requested:", args.model, flush=True)
    print("Development rows:", len(X), flush=True)
    print("Reserved test rows:", len(X_test), flush=True)
    output = run_adaptive_supervisor(
        X,
        y,
        reference,
        OllamaClient(model=args.model, timeout_seconds=args.timeout),
        assessment_store=LocalMemoryStore(ROOT / "artifacts/memory/assessments"),
        comparison_store=LocalMemoryStore(ROOT / "artifacts/memory/comparisons"),
        search_store=LocalSearchStore(ROOT / "artifacts/searches"),
        dataset_version_id="sklearn-breast-cancer-development-v1",
        evaluation_protocol_id="stratified-holdout-20pct-seed42-v1",
        total_max_evaluations=12,
        max_cycles=2,
        patience=1,
        minimum_improvement=0.001,
        comparison_max_evaluations=2,
        search_max_evaluations=4,
        offspring_per_parent=1,
        survivor_count=1,
        max_generations=2,
        timeout_seconds=30,
        search_timeout_seconds=120,
        research_timeout_seconds=args.timeout,
        objective=(
            "Improve validation macro F1. Propose one supported comparison. "
            "Evidence IDs cite facts and do not select feature columns."
        ),
    )

    for entry in output["cycles"]:
        workflow = entry["workflow"]
        comparison = workflow["comparison_cycle"]["comparison_record"]
        print("\nCycle:", entry["cycle"])
        print("Comparison ID:", comparison["record_id"])
        print("Cycle evaluations:", entry["evaluations"])
        print("Cumulative evaluations:", entry["cumulative_evaluations"])
        print("Research objective:", entry["research_objective"])
        if workflow["search_record"] is not None:
            print("Search ID:", workflow["search_record"]["search_id"])
            print("Material improvement:", entry["material_improvement"])
            print("Stale cycles:", entry["stale_cycles"])
        else:
            print("Search skipped:", workflow["stop_reason"])

    print("\nCompleted cycles:", output["completed_cycles"])
    print("Stop reason:", output["stop_reason"])
    print("Total evaluations:", output["total_evaluations"])
    print("Total evaluation budget:", output["total_max_evaluations"])
    if output["best_observed"] is not None:
        best = output["best_observed"]
        print("Best observed model:", best["pipeline"]["model"]["name"])
        print("Best validation macro F1:", best["metrics"]["f1_macro"])
    print("Promotion allowed:", output["promotion_allowed"])

    assert output["completed_cycles"] <= 2
    assert output["total_evaluations"] <= 12
    assert output["promotion_allowed"] is False
    print("PASS: adaptive Supervisor respected cycle and evaluation limits")
    print("Cycle records were saved and verified; this summary was not persisted.")
    print("Reserved test rows were not assessed or used for execution.")
    print("Repeated holdout selection can overfit; generalization is not established.")


if __name__ == "__main__":
    main()
