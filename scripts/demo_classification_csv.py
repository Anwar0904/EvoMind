import argparse
import json
from pathlib import Path
from uuid import uuid4

from backend.data.csv_preparation import prepare_classification_csv


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare a local classification CSV without training."
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--numeric-columns", nargs="*", default=[])
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--test-seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-seed", type=int, default=17)
    args = parser.parse_args(argv)

    prepared = prepare_classification_csv(
        args.csv,
        target_column=args.target,
        numeric_columns=args.numeric_columns,
        test_fraction=args.test_fraction,
        test_seed=args.test_seed,
        validation_fraction=args.validation_fraction,
        validation_seed=args.validation_seed,
    )
    report = {
        "schema_version": "1.0",
        "mode": "csv_preparation_only",
        "provenance": prepared.provenance,
        "development_assessment": prepared.assessment,
        "fit_evaluations": 0,
        "provider_calls": 0,
        "promotion_allowed": False,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    root = Path("artifacts/evaluations/csv_preparation")
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"{uuid4()}.json"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    if json.loads(output.read_text(encoding="utf-8")) != report:
        raise RuntimeError("Saved preparation report did not match readback.")

    print("Assessment status:", prepared.assessment["status"])
    print("Development rows:", len(prepared.y_development))
    print("Reserved test rows:", len(prepared.y_test))
    features = prepared.assessment["feature_recommendations"]
    print("Recommended numeric features:", features["numeric_columns"])
    print("Recommended categorical features:", features["categorical_columns"])
    print("Saved preparation:", output)
    print("PASS: finite JSON report saved and readback matched")
    print("No model fitting or provider calls were performed.")
    return report


if __name__ == "__main__":
    main()
