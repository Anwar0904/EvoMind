import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer

from backend.evolution.storage import LocalSearchStore
from backend.models.prediction import predict_verified_classification
from backend.models.storage import LocalModelStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("search_id", help="ID of an existing linked demo model")
    args = parser.parse_args()

    stores = {
        "link_store": LocalSearchStore(ROOT / "artifacts/model_links"),
        "model_store": LocalModelStore(ROOT / "artifacts/models"),
        "search_store": LocalSearchStore(ROOT / "artifacts/searches"),
        "final_store": LocalSearchStore(ROOT / "artifacts/final_evaluations"),
    }
    rows = load_breast_cancer(as_frame=True).data.iloc[:5].copy()
    output = predict_verified_classification(args.search_id, rows, **stores)

    link = stores["link_store"].load(args.search_id)
    reference = stores["model_store"].load_trusted(
        link["model_id"],
        expected_manifest_sha256=link["model_manifest_sha256"],
    )
    np.testing.assert_array_equal(
        output["result"]["predictions"],
        reference.predict(rows),
    )

    print("Search ID:", output["search_id"])
    print("Model ID:", output["model_id"])
    print("Rows predicted:", len(rows))
    print("Predictions:", output["result"]["predictions"])
    print("PASS: verified prediction matches the saved model")


if __name__ == "__main__":
    main()
