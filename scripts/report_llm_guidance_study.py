"""Report an existing study ledger without running experiments."""
import argparse
import json
import os
from pathlib import Path

from backend.evaluation.study_reporting import build_study_report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Report all planned study cases without generation or fits."
    )
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.ledger_root.resolve()
    output = args.output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Report output must be outside the source ledger.")
    if output.exists():
        raise FileExistsError("Report output already exists.")
    report = build_study_report(root)
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    if json.loads(output.read_text(encoding="utf-8")) != report:
        raise ValueError("Study report differs on readback.")
    for batch in report["batches"]:
        print(
            batch["dataset"], "|", batch["status"],
            "| saved cases:", batch["saved_cases"],
            "| missing cases:", batch["missing_cases"],
        )
    print(
        "Reserved fits:", report["reserved_fits"],
        "| actual fits:", report["actual_fits"],
        "| recorded case fits:", report["recorded_case_fits"],
    )
    print("Saved:", output)
    print("PASS: report readback matched; no generation or fits")
    return report


if __name__ == "__main__":
    main()
