import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

from backend.evaluation.metrics import evaluate_classification
from backend.evaluation.splitting import split_classification_data
from backend.ml.prediction import predict_classification_pipeline
from backend.ml.training import train_classification_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # Built-in sample dataset for an engineering demonstration.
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

    # Split before fitting any preprocessing or model.
    split = split_classification_data(
        X,
        y,
        validation_fraction=0.2,
        random_seed=42,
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

    print("Dataset: scikit-learn breast cancer sample")
    print("Training rows:", len(split.X_train))
    print("Validation rows:", len(split.X_validation))
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Macro F1:", round(metrics["f1_macro"], 4))
    print("PASS: split -> train -> predict -> evaluate completed")
    print("Demo only: this is not a comparative research benchmark.")


if __name__ == "__main__":
    main()