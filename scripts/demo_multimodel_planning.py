from copy import deepcopy
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.comparison_execution import execute_comparison_plan
from backend.agents.critic import critique_comparison_record
from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.experiment_planner import plan_research_comparisons
from backend.memory.comparison_records import (
    build_comparison_record,
    load_comparison_record,
    save_comparison_record,
    verify_comparison_record,
)
from backend.memory.storage import LocalMemoryStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = load_breast_cancer(as_frame=True)
    X, X_test, y, y_test = train_test_split(
        dataset.data, dataset.target,
        test_size=0.2, random_state=42, stratify=dataset.target,
    )
    assert set(X.index).isdisjoint(X_test.index)
    assessment = assess_classification_dataset(X, y)
    reference = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text(encoding="utf-8")
    )
    reference["model"] = {
        "name": "random_forest",
        "hyperparameters": {
            "n_estimators": 137,
            "max_depth": 7,
            "min_samples_leaf": 3,
            "max_features": "log2",
            "class_weight": "balanced",
            "random_state": 42,
        },
    }
    original_reference = deepcopy(reference)
    schema = json.loads(
        (ROOT / "contracts/research-hypotheses.v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    rules = schema["properties"]["hypotheses"]["items"]["allOf"]
    statements = {
        rule["if"]["properties"]["comparison"]["const"]:
        rule["then"]["properties"]["statement"]["const"]
        for rule in rules
    }
    comparisons = [
        "logistic_regression_vs_random_forest",
        "standard_scaling_vs_no_scaling",
        "class_weight_none_vs_balanced",
    ]
    research = {
        "schema_version": "1.0",
        "agent": "research",
        "assessment_status": assessment["status"],
        "objective": "Improve validation macro F1",
        "hypotheses": [
            {
                "hypothesis_id": f"H{index}",
                "comparison": comparison,
                "statement": statements[comparison],
                "evidence_ids": (
                    ["target"]
                    if comparison == "class_weight_none_vs_balanced"
                    else ["column/0"]
                ),
                "rationale": "Measure this supported comparison under fixed controls.",
            }
            for index, comparison in enumerate(comparisons, start=1)
        ],
        "limitations": ["Hand-authored hypotheses; one holdout cannot establish generalization."],
    }
    plan = plan_research_comparisons(
        research, assessment, reference,
        max_evaluations=6, timeout_seconds=30,
    )
    result = execute_comparison_plan(
        plan, research, assessment, reference, X, y
    )
    record = build_comparison_record(
        result, plan, research, assessment, reference, X, y,
        dataset_version_id="sklearn-breast-cancer-development-v1",
        evaluation_protocol_id="stratified-holdout-20pct-seed42-v1",
    )
    store = LocalMemoryStore(ROOT / "artifacts/memory/comparisons")
    saved_path = save_comparison_record(record, store)
    loaded = load_comparison_record(record["record_id"], store)
    verify_comparison_record(loaded, X, y)
    assert loaded == record
    assert reference == original_reference
    review = critique_comparison_record(loaded)

    print("Hypothesis source: hand-authored demonstration")
    print("Reference model:", reference["model"]["name"])
    print("Comparison record ID:", record["record_id"])
    print("Saved comparison:", saved_path)
    print("Attempted evaluations:", result["attempted_evaluations"])
    print("Completed evaluations:", result["completed_evaluations"])
    print("Failed evaluations:", result["failed_evaluations"])
    for planned, decision in zip(plan["comparisons"], review["reviews"], strict=True):
        print("\nComparison:", planned["comparison"])
        print("Models:", planned["baseline"]["model"]["name"],
              "versus", planned["candidate"]["model"]["name"])
        print("Outcome:", decision["outcome"])
        print("Macro F1 delta:", decision["f1_macro_delta"])
    print("Reserved test rows:", len(X_test))
    print("PASS: forest-reference comparisons executed, persisted, and verified")
    print("No LLM request or model promotion was performed.")


if __name__ == "__main__":
    main()
