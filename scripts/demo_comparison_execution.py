import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.comparison_execution import execute_comparison_plan
from backend.memory.comparison_records import (
    build_comparison_record,
    load_comparison_record,
    save_comparison_record,
    verify_comparison_record,
)
from backend.memory.storage import LocalMemoryStore
from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.experiment_planner import (
    plan_research_comparisons,
    validate_comparison_plan,
)


ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = load_breast_cancer(as_frame=True)
    X_development, X_test, y_development, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42,
        stratify=dataset.target,
    )
    assert set(X_development.index).isdisjoint(X_test.index)

    assessment = assess_classification_dataset(
        X_development, y_development,
        validation_fraction=0.2, random_seed=42,
    )
    reference = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text(
            encoding="utf-8"
        )
    )
    schema = json.loads(
        (ROOT / "contracts/research-hypotheses.v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    rules = schema["properties"]["hypotheses"]["items"]["allOf"]
    hypotheses = []
    for number, rule in enumerate(rules, start=1):
        comparison = rule["if"]["properties"]["comparison"]["const"]
        hypotheses.append({
            "hypothesis_id": f"H{number}",
            "comparison": comparison,
            "statement": rule["then"]["properties"]["statement"]["const"],
            "evidence_ids": (
                ["target"] if comparison == "class_weight_none_vs_balanced"
                else ["column/0"]
            ),
            "rationale": (
                "Hand-authored demo hypothesis: measure this supported "
                "comparison with unrelated settings held fixed."
            ),
        })
    research = {
        "schema_version": "1.0",
        "agent": "research",
        "assessment_status": assessment["status"],
        "objective": "Improve validation macro F1",
        "hypotheses": hypotheses,
        "limitations": [
            "Hand-authored demonstration hypotheses have not been tested."
        ],
    }

    plan = plan_research_comparisons(
        research, assessment, reference,
        max_evaluations=6, timeout_seconds=30,
    )
    validate_comparison_plan(plan, research, assessment, reference)

    assert plan["planned_evaluations"] == 6
    assert plan["settings"]["random_seed"] == 42
    assert plan["settings"]["numeric_columns"] == list(dataset.data.columns)

    print("Hypothesis source: hand-authored demonstration")
    print("Development rows:", len(X_development))
    print("Reserved test rows:", len(y_test))
    print("Assessment status:", assessment["status"])
    print("Primary metric:", plan["primary_metric"])
    print("Planned evaluations:", plan["planned_evaluations"])
    print("Evaluation budget:", plan["max_evaluations"])
    print("Recorded timeout per evaluation:", plan["timeout_seconds"])
    for comparison in plan["comparisons"]:
        print(
            comparison["hypothesis_id"],
            comparison["comparison"],
            comparison["baseline"]["model"]["name"],
            "versus",
            comparison["candidate"]["model"]["name"],
        )
    result = execute_comparison_plan(
        plan, research, assessment, reference,
        X_development, y_development,
    )
    store = LocalMemoryStore(ROOT / "artifacts" / "memory" / "comparisons")
    record = build_comparison_record(
        result, plan, research, assessment, reference,
        X_development, y_development,
        dataset_version_id="sklearn-breast-cancer-development-v1",
        evaluation_protocol_id="stratified-holdout-20pct-seed42-v1",
    )
    saved = save_comparison_record(record, store)
    loaded = load_comparison_record(
        record["record_id"], LocalMemoryStore(store.root)
    )
    assert loaded == record
    verify_comparison_record(loaded, X_development, y_development)
    print("Comparison record ID:", record["record_id"])
    print("Saved comparison:", saved)
    print("PASS: comparison record read back and verified against live inputs")

    print("Attempted evaluations:", result["attempted_evaluations"])
    print("Completed evaluations:", result["completed_evaluations"])
    print("Failed evaluations:", result["failed_evaluations"])
    for comparison in result["comparisons"]:
        print("\nComparison:", comparison["comparison"])
        print("Status:", comparison["status"])
        print("Baseline metrics:", comparison["baseline"]["metrics"])
        print("Candidate metrics:", comparison["candidate"]["metrics"])
        print("Macro F1 delta:", comparison["f1_macro_delta"])
        for role in ("baseline", "candidate"):
            print(role, "converged:", comparison[role]["converged"])
            if comparison[role]["warnings"]:
                print(role, "warnings:", comparison[role]["warnings"])
            if comparison[role]["error"] is not None:
                print(role, "error:", comparison[role]["error"])
    assert result["attempted_evaluations"] == plan["planned_evaluations"]
    assert result["failed_evaluations"] == 0, "Inspect failed worker diagnostics."
    print("PASS: real timed comparisons completed on development data")
    print("Reserved test rows were not assessed or used for comparisons.")
    print("These holdout differences do not establish statistical significance.")


if __name__ == "__main__":
    main()
