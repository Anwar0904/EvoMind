import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
from sklearn.datasets import load_breast_cancer

from backend.evaluation.metrics import evaluate_classification
from backend.evaluation.splitting import split_classification_data
from backend.experiments.provenance import collect_code_provenance
from backend.experiments.storage import LocalExperimentStore
from backend.ml.prediction import predict_classification_pipeline
from backend.ml.training import train_classification_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    experiment_id = str(uuid4())
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()

    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()

    specification = json.loads(
        (
            PROJECT_ROOT
            / "contracts"
            / "examples"
            / "pipeline.v1.json"
        ).read_text(encoding="utf-8")
    )

    random_seed = 42
    validation_fraction = 0.2

    split = split_classification_data(
        X,
        y,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
    )

    pipeline = train_classification_pipeline(
        specification,
        split.X_train,
        split.y_train,
        numeric_columns=X.columns.tolist(),
        categorical_columns=[],
    )

    result = predict_classification_pipeline(
        pipeline,
        split.X_validation,
    )

    predictions = pd.Series(
        result["predictions"],
        index=split.X_validation.index,
        name="prediction",
    )

    metrics = evaluate_classification(
        split.y_validation,
        predictions,
    )
    duration_seconds = perf_counter() - started

    # Fingerprint this demo's ordered data and its column names.
    # This format is specific to the built-in numeric demonstration.
    dataset_content = {
        "columns": X.columns.tolist(),
        "features": X.to_numpy().tolist(),
        "target_name": y.name,
        "target": y.tolist(),
        "row_ids": X.index.tolist(),
    }
    dataset_bytes = json.dumps(
        dataset_content,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    record = {
        "record_type": "local_classification_demo",
        "record_version": "1.0",
        "experiment_id": experiment_id,
        "status": "completed",
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": duration_seconds,
        "dataset": {
            "name": "sklearn_breast_cancer",
            "fingerprint_method": "demo_ordered_json_sha256_v1",
            "fingerprint": hashlib.sha256(dataset_bytes).hexdigest(),
            "rows": len(X),
            "columns": X.columns.tolist(),
        },
        "pipeline_specification": specification,
        "feature_selection": {
            "numeric_columns": X.columns.tolist(),
            "categorical_columns": [],
        },
        "evaluation": {
            "method": "stratified_holdout",
            "random_seed": random_seed,
            "validation_fraction": validation_fraction,
            "training_row_ids": split.X_train.index.tolist(),
            "validation_row_ids": split.X_validation.index.tolist(),
        },
        "validation_metrics": metrics,
        "environment": {
            "python": platform.python_version(),
            "pandas": version("pandas"),
            "scikit_learn": version("scikit-learn"),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
        "code_provenance": collect_code_provenance(PROJECT_ROOT),
        "limitations": [
            "Development demo, not a research benchmark.",
            "No final untouched test-set evaluation.",
            "Model artifact is not saved.",
            "A dirty working tree is flagged, not captured as a source snapshot.",
            "Runtime resource limits are not enforced.",
        ],
    }

    store = LocalExperimentStore(
        PROJECT_ROOT / "artifacts" / "experiments"
    )
    saved_path = store.save(record)

    restored = store.load(experiment_id)
    if restored != record:
        raise RuntimeError("Saved record differs from the original.")

    print("Experiment ID:", experiment_id)
    print("Training rows:", len(split.X_train))
    print("Validation rows:", len(split.X_validation))
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Macro F1:", round(metrics["f1_macro"], 4))
    print("Saved record:", saved_path)
    print("PASS: actual demo results saved and read back correctly")


if __name__ == "__main__":
    main()