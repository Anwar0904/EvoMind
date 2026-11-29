"""Save a trusted local development refit linked to a completed final receipt."""
import argparse
import json
from pathlib import Path

from backend.models.csv_classification import export_classification

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--search-report", required=True, type=Path)
    parser.add_argument("--final-receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fit-timeout", type=float, default=60)
    args = parser.parse_args(argv)
    metadata = export_classification(
        args.csv, json.loads(args.search_report.read_text()),
        json.loads(args.final_receipt.read_text()),
        output_path=args.output, timeout_seconds=args.fit_timeout)
    print("Saved model:", args.output.resolve())
    print("Selected:", metadata["pipeline"]["model"]["name"])
    print("Training rows:", metadata["training_rows"])
    print("Test rescored: no")
    print("PASS: development refit saved; serialization roundtrip verified")


if __name__ == "__main__":
    main()
