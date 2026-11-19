"""Run regression from a real script so macOS spawned workers can import main."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from backend.evolution.regression_search import run_csv_regression_search
from backend.evolution.environment import current_search_environment
from backend.experiments.provenance import collect_code_provenance

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bounded CSV regression search; lower RMSE wins.")
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--numeric-columns", nargs="*", default=[])
    parser.add_argument("--strategy", choices=("mutation_only", "random"), default="mutation_only")
    parser.add_argument("--max-evaluations", type=int, default=12)
    parser.add_argument("--fit-timeout", type=float, default=30)
    parser.add_argument("--search-timeout", type=float, default=180)
    parser.add_argument("--test-seed", type=int, default=42)
    parser.add_argument("--validation-seed", type=int, default=17)
    parser.add_argument("--sampling-seed", type=int, default=17)
    args = parser.parse_args(argv)
    report = run_csv_regression_search(
        args.csv, target_column=args.target, numeric_columns=args.numeric_columns,
        strategy=args.strategy, max_evaluations=args.max_evaluations,
        timeout_seconds=args.fit_timeout, search_timeout_seconds=args.search_timeout,
        test_seed=args.test_seed, validation_seed=args.validation_seed,
        sampling_seed=args.sampling_seed)
    report["code_provenance"] = collect_code_provenance(ROOT)
    report["search_environment"] = current_search_environment()
    report["recorded_at"] = datetime.now(timezone.utc).isoformat()
    destination = ROOT / "artifacts/evaluations/csv_regression" / f"{uuid4()}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if json.loads(destination.read_text()) != report:
        raise RuntimeError("Regression report readback mismatch.")
    print("Task: regression")
    print("Actual fits:", report["actual_fit_evaluations"])
    print("Saved search:", destination)
    if report["status"] != "completed":
        raise RuntimeError("All regression fits failed; report preserved.")
    best = report["result"]["ranked"][0]
    print("Selected:", best["pipeline"]["model"]["name"])
    print("Validation metrics:", best["metrics"])
    print("Reserved test evaluation: not_performed")
    print("PASS: finite JSON report saved and readback matched")
    return report


if __name__ == "__main__":
    main()
