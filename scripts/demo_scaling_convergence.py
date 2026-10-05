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

    research["hypotheses"] = [
        hypothesis for hypothesis in research["hypotheses"]
        if hypothesis["comparison"] == "standard_scaling_vs_no_scaling"
    ]
    seeds = [17, 23, 42]
    iteration_limits = [500, 5000, 20000]
    studies = []

    for limit in iteration_limits:
        study_reference = deepcopy(reference)
        study_reference["model"] = {
            "name": "logistic_regression",
            "hyperparameters": {
                "C": 1.0,
                "max_iter": limit,
                "class_weight": None,
            },
        }
        study_plan = plan_research_comparisons(
            research, assessment, study_reference,
            max_evaluations=2,
            timeout_seconds=30,
        )
        result = evaluate_repeated_comparisons(
            study_plan, research, assessment, study_reference, X, y,
            random_seeds=seeds,
            max_evaluations=6,
        )
        studies.append({"max_iter": limit, "result": result})
        summary = result["summaries"][0]
        print("\nIteration limit:", limit)
        print("Converged pairs:", summary["converged_pairs"])
        print("Non-converged pairs:", summary["nonconverged_pairs"])
        print("Incomplete pairs:", summary["incomplete_pairs"])
        print("Mean macro F1 delta:", summary["mean_f1_macro_delta"])
        for run in result["runs"]:
            pair = run["comparisons"][0]
            print(
                "Seed:", run["random_seed"],
                "unscaled converged:", pair["baseline"]["converged"],
                "scaled converged:", pair["candidate"]["converged"],
            )

    report = {
        "schema_version": "1.0",
        "study": "logistic_scaling_iteration_limits",
        "iteration_limits": iteration_limits,
        "random_seeds": seeds,
        "total_max_evaluations": 18,
        "attempted_evaluations": sum(
            study["result"]["attempted_evaluations"] for study in studies
        ),
        "studies": studies,
        "promotion_allowed": False,
        "limitations": [
            "Iteration limits are prescribed study conditions, not retries.",
            "Each fit has a 30-second timeout; convergence is not guaranteed.",
            "Overlapping development splits are dependent.",
            "This study does not establish significance or generalization.",
        ],
    }
    assert report["attempted_evaluations"] == 18
    destination = (
        ROOT / "artifacts" / "evaluations" / "convergence"
        / f"{uuid4()}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    assert json.loads(destination.read_text(encoding="utf-8")) == report

    print("\nAttempted evaluations:", report["attempted_evaluations"])
    print("Saved study:", destination)
    print("Reserved test rows:", len(X_test))
    print("PASS: prescribed iteration limits were evaluated within budget")
    print("No model promotion or reserved test evaluation was performed.")


if __name__ == "__main__":
    main()
