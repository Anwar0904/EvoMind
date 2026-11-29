"""Predict rows from a trusted local classification model; output follows input order."""
import argparse
import json
from pathlib import Path

from backend.models.csv_classification import predict_classification_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--trust-local-model", action="store_true",
                        help="Load only your own trusted model. Joblib can execute code.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; choose a new path.")
    result = predict_classification_csv(args.model, args.csv, trusted=args.trust_local_model,
                                    timeout_seconds=args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if json.loads(args.output.read_text()) != result:
        raise RuntimeError("Prediction readback mismatch.")
    print("Rows predicted:", result["row_count"])
    print("Classes (probability column order):", result["classes"])
    print("Predictions:", result["predictions"][:10])
    print("Saved predictions:", args.output.resolve())
    print("PASS: finite predictions saved and readback matched")


if __name__ == "__main__":
    main()
