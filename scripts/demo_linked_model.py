from backend.models.records import (
    build_model_link, save_model_link, validate_model_link,
)

import numpy as np
from backend.models.storage import LocalModelStore

import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from backend.evaluation.provenance import (
    evaluate_verified_final_classification_with_model,
    fingerprint_partitions,
)
from backend.evaluation.records import (
    build_final_evaluation_record,
    save_final_evaluation_record,
)
from backend.evaluation.test_partition import reserve_classification_test_set
from backend.evolution.records import build_search_record, save_search_record
from backend.evolution.search import run_population_search
from backend.evolution.storage import LocalSearchStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = load_breast_cancer(as_frame=True)
    partition = reserve_classification_test_set(
        dataset.data, dataset.target,
        test_fraction=0.2,
        random_seed=42,
    )
    parent = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text()
    )
    data_fingerprints = fingerprint_partitions(partition)

    configuration = {
        "offspring_per_parent": 2,
        "survivor_count": 2,
        "max_generations": 2,
        "numeric_columns": dataset.data.columns.tolist(),
        "categorical_columns": [],
        "validation_fraction": 0.2,
        "random_seed": 42,
        "timeout_seconds": 30,
        "crossover_per_pair": 2,
        "max_evaluations": 6,
        "search_timeout_seconds": 120,
    }

    result = run_population_search(
        [parent],
        partition.X_development,
        partition.y_development,
        **configuration,
    )
    record = build_search_record(
        result,
        dataset_version_id="breast-cancer-development-80pct-seed42-v1",
        evaluation_protocol_id="development-holdout-20pct-seed42-v1",
        configuration={
            **configuration,
            "data_fingerprints": data_fingerprints,
        },
    )
    path = save_search_record(
        record, LocalSearchStore(ROOT / "artifacts/searches")
    )

    final, fitted = evaluate_verified_final_classification_with_model(
        record,
        partition,
        numeric_columns=configuration["numeric_columns"],
        categorical_columns=configuration["categorical_columns"],
    )

    final_record = build_final_evaluation_record(
        final,
        record,
        test_protocol_id="reserved-test-20pct-seed42-v1",
    )
    final_store = LocalSearchStore(ROOT / "artifacts/final_evaluations")
    final_path = save_final_evaluation_record(
        final_record,
        search_store=LocalSearchStore(ROOT / "artifacts/searches"),
        final_store=final_store,
    )

    model_store = LocalModelStore(ROOT / "artifacts/models")
    model_id = record["search_id"]
    model_path = model_store.save(fitted, model_id=model_id)

    sources = {
        "model_store": model_store,
        "search_store": LocalSearchStore(ROOT / "artifacts/searches"),
        "final_store": LocalSearchStore(ROOT / "artifacts/final_evaluations"),
    }
    link = build_model_link(
        model_id, record["search_id"], **sources
    )
    link_store = LocalSearchStore(ROOT / "artifacts/model_links")
    link_path = save_model_link(
        link, link_store=link_store, **sources
    )
    saved_link = link_store.load(record["search_id"])
    assert saved_link == link, "Model-link read-back mismatch"
    validate_model_link(saved_link, **sources)
    print("Saved model link:", link_path)
    print("PASS: model, search, and final-report references verified")

    loaded = model_store.load_trusted(model_id)

    np.testing.assert_array_equal(
        fitted.predict(partition.X_test),
        loaded.predict(partition.X_test),
    )
    np.testing.assert_allclose(
        fitted.predict_proba(partition.X_test),
        loaded.predict_proba(partition.X_test),
        rtol=0,
        atol=0,
    )
    print("Saved model:", model_path)
    print("PASS: loaded final model reproduces predictions and probabilities")

    loaded = final_store.load(record["search_id"])
    if loaded != final_record:
        raise RuntimeError("Final report did not read back correctly.")

    print("Search ID:", record["search_id"])
    print("Development rows:", final["development_rows"])
    print("Reserved test rows:", final["test_rows"])
    print("Search evaluations:", result["total_evaluations"])
    print("Selected validation metrics:", result["survivors"][0]["metrics"])
    print("Final test metrics:", final["test_metrics"])
    print("Final fit converged:", final["converged"])
    print("Saved search:", path)
    print("Saved final report:", final_path)
    for warning in final["warnings"]:
        print("Warning:", warning["category"], warning["message"])
    print("PASS: search and linked final report saved and read back correctly")


if __name__ == "__main__":
    main()
