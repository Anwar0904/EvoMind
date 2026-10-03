import argparse
from pathlib import Path

import pandas as pd

from backend.memory.reasoning_records import load_reasoning_record
from backend.memory.retrieval import find_verified_assessments
from backend.memory.storage import LocalMemoryStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reasoning-id", required=True)
    args = parser.parse_args()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55],
        "city": ["Lahore", "Peshawar"] * 4,
    })
    y = pd.Series([0, 1] * 4, name="target")

    assessment_store = LocalMemoryStore(
        ROOT / "artifacts/memory/assessments"
    )
    reasoning_store = LocalMemoryStore(
        ROOT / "artifacts/memory/reasoning"
    )
    report = find_verified_assessments(
        X,
        y,
        assessment_store,
        dataset_version_id="assessment-memory-demo-development-v1",
        evaluation_protocol_id="stratified-half-seed42-v1",
        validation_fraction=0.5,
        random_seed=42,
        limit=5,
    )
    if not report["records"]:
        raise RuntimeError("No verified assessment matched the live inputs.")

    reasoning = load_reasoning_record(
        args.reasoning_id, reasoning_store, assessment_store
    )
    source_id = reasoning["source_assessment"]["record_id"]
    matches = {
        record["record_id"]: record
        for record in report["records"]
    }
    if source_id not in matches:
        raise RuntimeError(
            "Reasoning source was not among the returned verified assessments."
        )

    print("Match policy:", report["match_policy"])
    print("Scanned records:", report["scanned_record_count"])
    print("Verified matches:", report["verified_match_count"])
    print("Source assessment:", source_id)
    print("Assessment status:", matches[source_id]["assessment"]["status"])
    print("Reasoning record:", reasoning["record_id"])
    print("Narrative review required:",
          reasoning["reasoning_output"]["narrative_review_required"])
    print("PASS: live inputs matched saved assessment and linked reasoning")
    print("No LLM request or suggested action was executed.")


if __name__ == "__main__":
    main()
