"""Evaluate a saved regression winner on its original reserved test partition."""
import argparse
import json
from pathlib import Path

from backend.evaluation.regression_final import evaluate_regression_final

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--search-report", required=True, type=Path)
    parser.add_argument("--fit-timeout", type=float, default=60)
    args = parser.parse_args(argv)
    report = json.loads(args.search_report.read_text())
    receipt, path = evaluate_regression_final(
        args.csv, report, output_dir=ROOT / "artifacts/evaluations/csv_regression_final",
        timeout_seconds=args.fit_timeout)
    print("Final receipt:", path)
    print("Status:", receipt["status"])
    if receipt["status"] != "completed":
        raise SystemExit("Final evaluation failed; receipt preserved and holdout retry blocked.")
    print("Selected:", receipt["pipeline"]["model"]["name"])
    print("Reserved test metrics:", receipt["test_metrics"])
    print("PASS: final receipt saved and readback matched")
    return receipt


if __name__ == "__main__":
    main()
