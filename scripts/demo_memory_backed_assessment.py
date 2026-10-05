from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.assessment_memory import assess_with_memory
from backend.memory.storage import LocalMemoryStore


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
    if not X_development.index.intersection(X_test.index).empty:
        raise RuntimeError("Development and reserved test rows overlap.")

    store = LocalMemoryStore(ROOT / "artifacts/memory/assessments")
    options = {
        "dataset_version_id": "sklearn-breast-cancer-memory-development-v1",
        "evaluation_protocol_id": "stratified-holdout-20pct-seed42-v1",
        "validation_fraction": 0.2,
        "random_seed": 42,
    }
    first = assess_with_memory(
        X_development, y_development, store, **options
    )
    files_before_reuse = set(store.root.glob("*.json"))

    second = assess_with_memory(
        X_development, y_development,
        LocalMemoryStore(store.root),
        **options,
    )
    if second["memory_source"] != "reused":
        raise RuntimeError("The second assessment did not reuse memory.")
    if first["assessment_record"] != second["assessment_record"]:
        raise RuntimeError("Assessment identity or content changed on reuse.")
    if set(store.root.glob("*.json")) != files_before_reuse:
        raise RuntimeError("Reuse unexpectedly published another record.")
    if first["assessment"] != second["assessment"]:
        raise RuntimeError("Assessment decision changed on reuse.")

    print("Development rows:", len(X_development))
    print("Reserved test rows:", len(X_test))
    print("First call:", first["memory_source"])
    print("Second call:", second["memory_source"])
    print("Assessment ID:", second["assessment_record"]["record_id"])
    print("Assessment status:", second["assessment"]["status"])
    print("PASS: verified assessment reused without publishing another record")
    print("Reserved test rows were not assessed; no model or LLM was run.")


if __name__ == "__main__":
    main()
