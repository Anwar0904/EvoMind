import argparse
from pathlib import Path

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.data_scientist_reasoning import reason_about_dataset
from backend.ai.ollama import OllamaClient
from backend.memory.assessment_records import (
    build_assessment_record,
    load_assessment_record,
    save_assessment_record,
    verify_assessment_record,
)
from backend.memory.reasoning_records import (
    build_reasoning_record,
    load_reasoning_record,
    save_reasoning_record,
)
from backend.memory.storage import LocalMemoryStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55],
        "city": ["Lahore", "Peshawar"] * 4,
    })
    y = pd.Series([0, 1] * 4, name="target")
    assessment = assess_classification_dataset(
        X, y, validation_fraction=0.5, random_seed=42
    )

    assessment_store = LocalMemoryStore(
        ROOT / "artifacts/memory/assessments"
    )
    reasoning_store = LocalMemoryStore(
        ROOT / "artifacts/memory/reasoning"
    )
    source = build_assessment_record(
        assessment,
        X,
        y,
        dataset_version_id="assessment-memory-demo-development-v1",
        evaluation_protocol_id="stratified-half-seed42-v1",
    )
    source_path = save_assessment_record(source, assessment_store)
    print("Saved assessment:", source_path, flush=True)

    loaded_source = load_assessment_record(
        source["record_id"],
        LocalMemoryStore(assessment_store.root),
    )
    verify_assessment_record(loaded_source, X, y)

    client = OllamaClient(
        model=args.model,
        timeout_seconds=args.timeout,
    )
    output = reason_about_dataset(
        client,
        loaded_source["assessment"],
        objective=(
            "Give one measured observation, at most one suggested action, "
            "and one limitation. Keep explanations under 25 words. "
            "Describe class balance accurately and preserve assessment status."
        ),
        timeout_seconds=args.timeout,
    )
    record = build_reasoning_record(output, loaded_source)
    reasoning_path = save_reasoning_record(
        record, reasoning_store, assessment_store
    )
    loaded_reasoning = load_reasoning_record(
        record["record_id"],
        LocalMemoryStore(reasoning_store.root),
        LocalMemoryStore(assessment_store.root),
    )
    if loaded_reasoning != record:
        raise RuntimeError("Reasoning record did not read back correctly.")

    print("Model requested:", args.model)
    print("Assessment status:", loaded_source["assessment"]["status"])
    print("Saved reasoning:", reasoning_path)
    print("Source assessment ID:", source["record_id"])
    print("Narrative review required:",
          loaded_reasoning["reasoning_output"]["narrative_review_required"])
    print("PASS: assessment and real LLM reasoning persisted with verified linkage")
    print("Narrative accuracy requires review; no suggested action was executed.")


if __name__ == "__main__":
    main()
