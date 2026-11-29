import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from backend.ai.factory import create_llm_client
from backend.evolution.csv_search import run_csv_classification_search
from backend.evolution.search_space import CSV_GRID, FIVE_FAMILY_GRID, LEGACY_GRID
from backend.evolution.environment import current_search_environment
from backend.experiments.provenance import collect_code_provenance


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None, *, report_path=None):
    import sys
    dispatch = argparse.ArgumentParser(add_help=False)
    dispatch.add_argument("--task", choices=("classification", "regression"), default="classification")
    task_args, argv = dispatch.parse_known_args(sys.argv[1:] if argv is None else argv)
    if task_args.task == "regression":
        from scripts.demo_csv_regression import main as regression_main
        if report_path is None:
            return regression_main(argv)
        return regression_main(argv, report_path=report_path)
    parser = argparse.ArgumentParser(description="Run bounded CSV classification search.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--metric", choices=("f1_macro", "accuracy"), default="f1_macro")
    parser.add_argument("--grid", choices=(CSV_GRID, FIVE_FAMILY_GRID, LEGACY_GRID), default=CSV_GRID,
                        help="Classification grid; use the legacy grid to replay older searches.")
    parser.add_argument("--numeric-columns", nargs="*", default=[])
    parser.add_argument(
        "--strategy", choices=("random", "mutation_only", "llm_guided"),
        default="mutation_only",
    )
    parser.add_argument(
        "--llm-scheduling",
        choices=("legacy", "after_measured_feedback"),
        default="legacy",
        help="Optional measured-feedback proposal scheduling.",
    )
    parser.add_argument(
        "--llm-feedback-format", choices=("legacy", "compact"),
        default="legacy", help="Format of measured evidence sent to the LLM.",
    )
    parser.add_argument("--max-evaluations", type=int, default=8)
    parser.add_argument("--fit-timeout", type=float, default=30)
    parser.add_argument("--search-timeout", type=float, default=120)
    parser.add_argument("--test-seed", type=int, default=42)
    parser.add_argument("--validation-seed", type=int, default=17)
    parser.add_argument("--sampling-seed", type=int, default=17)
    parser.add_argument("--provider", choices=("ollama", "openai", "anthropic"), default="ollama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-llm-calls", type=int, default=1)
    parser.add_argument("--call-timeout", type=float, default=60)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--generation-options", type=json.loads, default=None)
    args = parser.parse_args(argv)
    if args.llm_feedback_format != "legacy" and args.strategy != "llm_guided":
        parser.error("--llm-feedback-format requires --strategy llm_guided.")
    if args.llm_scheduling != "legacy" and args.strategy != "llm_guided":
        parser.error("--llm-scheduling requires --strategy llm_guided.")

    if args.strategy != "llm_guided" and any(
        value is not None for value in
        (args.model, args.max_output_tokens, args.generation_options)
    ):
        parser.error("Model settings require --strategy llm_guided.")

    client = None
    if args.strategy == "llm_guided":
        client = create_llm_client(
            args.provider, args.model,
            timeout_seconds=args.call_timeout,
            max_output_tokens=args.max_output_tokens,
            generation_options=args.generation_options,
        )

    reference = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text(encoding="utf-8")
    )
    reference["model"]["hyperparameters"]["max_iter"] = 5000
    report = run_csv_classification_search(
        args.csv, reference, grid_name=args.grid,
        target_column=args.target,
        numeric_columns=args.numeric_columns, selection_metric=args.metric,
        strategy=args.strategy,
        max_evaluations=args.max_evaluations,
        timeout_seconds=args.fit_timeout,
        search_timeout_seconds=args.search_timeout,
        test_seed=args.test_seed,
        validation_seed=args.validation_seed,
        sampling_seed=args.sampling_seed,
        llm_client=client,
        max_llm_calls=args.max_llm_calls,
        max_call_seconds=args.call_timeout,
        llm_scheduling=args.llm_scheduling,
        llm_feedback_format=args.llm_feedback_format,
    )
    report["code_provenance"] = collect_code_provenance(ROOT)
    report["search_environment"] = current_search_environment()
    report["recorded_at"] = datetime.now(timezone.utc).isoformat()
    report["provider_requested"] = None if client is None else {
        "provider": args.provider,
        "model": client.model,
        "generation_options": args.generation_options,
        "max_output_tokens": args.max_output_tokens,
        "call_timeout_seconds": args.call_timeout,
    }

    encoded = json.dumps(report, indent=2, allow_nan=False)
    destination = Path(report_path) if report_path is not None else ROOT / "artifacts/evaluations/csv_search" / f"{uuid4()}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if report_path is not None:
        from backend.evaluation.csv_final import _write_final_receipt
        _write_final_receipt(destination, report)
    else:
        with destination.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    if json.loads(destination.read_text(encoding="utf-8")) != report:
        raise RuntimeError("Saved CSV search report did not match readback.")

    print("Strategy:", report["strategy"])
    print("Optimize:", args.metric)
    print("Actual fits:", report["actual_fit_evaluations"])
    print("Actual provider calls:", report["actual_model_calls"])
    print("Reserved test evaluation:", report["reserved_test_evaluation"])
    print("Saved search:", destination)
    print("PASS: finite JSON report saved and readback matched")
    return report


if __name__ == "__main__":
    main()
