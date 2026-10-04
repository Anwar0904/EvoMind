import argparse
import json
from pathlib import Path

from backend.evaluation.csv_final import run_csv_final_evaluation

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_DIRECTORY = ROOT / "artifacts/evaluations/csv_final"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate a saved CSV search winner on its reserved test partition."
    )
    parser.add_argument("--csv", required=True)
    parser.add_argument("--search-report", required=True)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args(argv)

    try:
        with Path(args.search_report).open("rb") as handle:
            body = handle.read(32 * 1024 * 1024 + 1)
        if len(body) > 32 * 1024 * 1024:
            raise ValueError("Search report exceeds the 32 MiB reading limit.")
        search_report = json.loads(body.decode("utf-8"))
        result = run_csv_final_evaluation(
            args.csv, search_report,
            receipt_directory=RECEIPT_DIRECTORY,
            timeout_seconds=args.timeout,
        )
    except (OSError, UnicodeError, ValueError, TimeoutError, RuntimeError) as exc:
        parser.error(str(exc))

    receipt_path = RECEIPT_DIRECTORY / (
        result["source_search_sha256"] + ".json"
    )
    saved = json.loads(receipt_path.read_text(encoding="utf-8"))
    if saved != result:
        raise RuntimeError("Final receipt readback did not match.")
    print("Final evaluation:", result["status"])
    print("Selected model:", result["selected_pipeline"]["model"]["name"])
    print("Test metrics:", json.dumps(result["report"]["test_metrics"], sort_keys=True))
    print("Converged:", result["report"]["converged"])
    print("Actual final fits:", result["actual_final_fit_evaluations"])
    print("Actual provider calls:", result["actual_model_calls"])
    print("Promotion allowed:", result["promotion_allowed"])
    print("Saved final evaluation:", receipt_path)
    print("PASS: finite final receipt saved and readback matched")


if __name__ == "__main__":
    main()
