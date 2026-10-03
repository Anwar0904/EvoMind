import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.assessed_search import run_assessed_population_search
from backend.agents.assessment_memory import assess_with_memory
from backend.memory.assessment_records import (
    load_assessment_record,
    memory_record_hash,
)
from backend.memory.storage import LocalMemoryStore
from backend.evolution.records import (
    build_assessed_search_record,
    load_search_record,
    save_search_record,
)
from backend.evolution.storage import LocalSearchStore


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
    context = {
        "dataset_version_id": "sklearn-breast-cancer-memory-development-v1",
        "evaluation_protocol_id": "stratified-holdout-20pct-seed42-v1",
        "validation_fraction": 0.2,
        "random_seed": 42,
    }
    prepared = assess_with_memory(
        X_development, y_development, store, **context
    )
    parent = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json")
        .read_text(encoding="utf-8")
    )

    response = run_assessed_population_search(
        [parent],
        X_development,
        y_development,
        assessment_store=store,
        offspring_per_parent=2,
        survivor_count=2,
        max_generations=2,
        timeout_seconds=30,
        max_evaluations=6,
        search_timeout_seconds=120,
        **context,
    )
    link = response["assessment_memory"]
    source = load_assessment_record(link["record_id"], store)
    if link["memory_source"] != "reused":
        raise RuntimeError("Search did not reuse the prepared assessment.")
    if link["record_id"] != prepared["assessment_record"]["record_id"]:
        raise RuntimeError("Search used a different assessment record.")
    if link["sha256"] != memory_record_hash(source):
        raise RuntimeError("Search assessment hash does not match storage.")
    if response["assessment"] != source["assessment"]:
        raise RuntimeError("Search assessment differs from its saved source.")

    result = response["search_result"]
    recommendations = response["assessment"]["feature_recommendations"]
    configuration = {
        "offspring_per_parent": 2,
        "survivor_count": 2,
        "max_generations": 2,
        "timeout_seconds": 30,
        "max_evaluations": 6,
        "search_timeout_seconds": 120,
        "numeric_columns": list(recommendations["numeric_columns"]),
        "categorical_columns": list(recommendations["categorical_columns"]),
        "validation_fraction": context["validation_fraction"],
        "random_seed": context["random_seed"],
    }
    record = build_assessed_search_record(
        response,
        configuration=configuration,
        assessment_store=store,
    )
    search_store = LocalSearchStore(ROOT / "artifacts/searches")
    saved_path = save_search_record(
        record, search_store, assessment_store=store
    )
    loaded = load_search_record(
        record["search_id"],
        LocalSearchStore(search_store.root),
        assessment_store=LocalMemoryStore(store.root),
    )
    if loaded != record:
        raise RuntimeError("Linked search did not read back correctly.")

    print("Search ID:", record["search_id"])
    print("Saved search:", saved_path)
    print("PASS: saved search assessment provenance verified on readback")
    print("Development rows:", len(X_development))
    print("Reserved test rows:", len(X_test))
    print("Assessment memory:", link["memory_source"])
    print("Assessment ID:", link["record_id"])
    print("Search evaluations:", result["total_evaluations"])
    print("Stop reason:", result["stop_reason"])
    print("Best validation macro F1:",
          result["survivors"][0]["metrics"]["f1_macro"])
    print("PASS: real search used a verified saved assessment")
    print("Reserved test rows were not used for assessment or search.")


if __name__ == "__main__":
    main()
