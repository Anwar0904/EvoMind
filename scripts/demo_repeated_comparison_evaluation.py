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

    from uuid import uuid4
    from backend.agents.repeated_comparison_evaluation import (
        evaluate_repeated_comparisons,
    )

    result = evaluate_repeated_comparisons(
        plan, research, assessment, reference, X, y,
        random_seeds=[17, 23, 42],
        max_evaluations=18,
    )
    destination = (
        ROOT / "artifacts" / "evaluations" / "repeated_comparisons"
        / f"{uuid4()}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    loaded = json.loads(destination.read_text(encoding="utf-8"))
    assert loaded == result
    assert result["attempted_evaluations"] == 18
    assert (
        result["completed_evaluations"] + result["failed_evaluations"]
        == result["attempted_evaluations"]
    )
    assert not result["promotion_allowed"]

    print("Split seeds:", result["random_seeds"])
    print("Attempted evaluations:", result["attempted_evaluations"])
    print("Completed evaluations:", result["completed_evaluations"])
    print("Failed evaluations:", result["failed_evaluations"])
    for summary in result["summaries"]:
        print("\nComparison:", summary["comparison"])
        print("Converged pairs:", summary["converged_pairs"])
        print("Non-converged pairs:", summary["nonconverged_pairs"])
        print("Incomplete pairs:", summary["incomplete_pairs"])
        print("Mean macro F1 delta:", summary["mean_f1_macro_delta"])
        print("Sample standard deviation:",
              summary["sample_std_f1_macro_delta"])
        print("Candidate wins:", summary["candidate_wins"])
        print("Baseline wins:", summary["baseline_wins"])
        print("Ties:", summary["ties"])
    print("\nSaved report:", destination)
    print("Reserved test rows:", len(X_test))
    print("PASS: repeated comparisons respected the budget and JSON readback matched")
    print("Summary statistics use only paired converged fits.")
    print("Overlapping development splits do not establish significance or generalization.")


if __name__ == "__main__":
    main()
