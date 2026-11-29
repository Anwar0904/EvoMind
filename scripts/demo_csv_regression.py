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


def main(argv=None, *, report_path=None):
    parser = argparse.ArgumentParser(description="Bounded CSV regression search with a selectable validation metric.")
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--metric", choices=("rmse", "mae", "r2"), default="rmse")
    parser.add_argument("--numeric-columns", nargs="*", default=[])
    parser.add_argument("--strategy", choices=("mutation_only", "random", "llm_guided"), default="mutation_only")
    parser.add_argument("--max-evaluations", type=int, default=12)
    parser.add_argument("--fit-timeout", type=float, default=30)
    parser.add_argument("--search-timeout", type=float, default=180)
    parser.add_argument("--test-seed", type=int, default=42)
    parser.add_argument("--validation-seed", type=int, default=17)
    parser.add_argument("--sampling-seed", type=int, default=17)
    parser.add_argument("--provider", choices=("ollama", "openai", "anthropic"), default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--max-llm-calls", type=int, default=1)
    parser.add_argument("--call-timeout", type=float, default=60)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--generation-options", type=json.loads)
    parser.add_argument("--checkpoint", type=Path, help="Persistent local search checkpoint.")
    parser.add_argument("--resume", action="store_true", help="Continue --checkpoint with unchanged settings.")
    parser.add_argument("--pause-after", type=int, help="Pause after this many additional fit attempts.")
    args = parser.parse_args(argv)
    client = None
    if args.strategy == "llm_guided":
        from backend.ai.factory import create_llm_client
        if args.provider != "ollama" and not args.model:
            parser.error("Hosted providers require --model.")
        client = create_llm_client(args.provider, args.model or "qwen2.5:3b",
                                   timeout_seconds=args.call_timeout,
                                   max_output_tokens=args.max_output_tokens,
                                   generation_options=args.generation_options)
    elif args.model or args.max_output_tokens is not None or args.generation_options is not None:
        parser.error("Model settings require --strategy llm_guided.")
    try:
        report = run_csv_regression_search(
            args.csv, target_column=args.target, numeric_columns=args.numeric_columns, selection_metric=args.metric,
            strategy=args.strategy, max_evaluations=args.max_evaluations,
            timeout_seconds=args.fit_timeout, search_timeout_seconds=args.search_timeout,
            test_seed=args.test_seed, validation_seed=args.validation_seed,
            sampling_seed=args.sampling_seed, llm_client=client,
            max_llm_calls=args.max_llm_calls, max_call_seconds=args.call_timeout,
            checkpoint_path=args.checkpoint, resume=args.resume, pause_after_evaluations=args.pause_after,
            provider_identity=None if client is None else {
                "provider": args.provider, "model": client.model,
                "max_output_tokens": args.max_output_tokens, "generation_options": args.generation_options})
    except KeyboardInterrupt:
        if args.checkpoint:
            print("\nSearch interrupted. Resume the same checkpoint with --resume.")
            print("An unfinished attempt is consumed; completed fits are retained.")
        else:
            print("\nSearch interrupted. No checkpoint was requested.")
        return None
    report["provider_requested"] = None if client is None else {
        "provider": args.provider, "model": client.model,
        "max_output_tokens": args.max_output_tokens, "generation_options": args.generation_options}
    report["code_provenance"] = collect_code_provenance(ROOT)
    report["search_environment"] = current_search_environment()
    report["recorded_at"] = datetime.now(timezone.utc).isoformat()
    destination = (Path(report_path) if report_path is not None else
                   ROOT / "artifacts/evaluations/csv_regression" / f"{uuid4()}.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if report_path is not None:
        from backend.evaluation.csv_final import _write_final_receipt
        _write_final_receipt(destination, report)
    else:
        with destination.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    if json.loads(destination.read_text()) != report:
        raise RuntimeError("Regression report readback mismatch.")
    print("Task: regression")
    print("Optimize:", args.metric)
    print("Actual fits:", report["actual_fit_evaluations"])
    print("Actual provider calls:", report["actual_model_calls"])
    if report.get("uncertain_model_call_attempts"):
        print("Interrupted provider attempts with unknown call count:",
              report["uncertain_model_call_attempts"])
    print("Saved search:", destination)
    if report["status"] == "paused":
        print("Search paused. Checkpoint:", args.checkpoint)
        print("Resume with the same settings and --resume; omit --pause-after to finish.")
        return report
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
