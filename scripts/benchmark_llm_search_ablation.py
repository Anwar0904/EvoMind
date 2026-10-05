from backend.evolution.search_space import classification_search_space, describe_classification_search_space
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean, stdev
from uuid import uuid4

from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split

from backend.agents.data_scientist import assess_classification_dataset
from backend.evolution.random_search import run_random_search
from backend.evolution.search import run_population_search
from scripts.benchmark_search_baselines import prepare_dataset
from backend.ai.benchmark_client import GridBoundedBenchmarkClient
from backend.ai.ollama import OllamaClient
from backend.ai.llm_provenance import collect_provider_runtime_provenance
from backend.ai.ollama import _validated_generation_options
from backend.ai.factory import create_llm_client, validate_provider_arguments

LOADERS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}
STRATEGIES = ("random", "mutation_only", "llm_guided")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=LOADERS, default=["iris"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 23])
    parser.add_argument("--max-evaluations", type=int, default=4)
    parser.add_argument(
        "--search-space", choices=("logistic", "mixed"), default="logistic",
    )
    parser.add_argument("--total-max-evaluations", type=int, default=24)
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
    parser.add_argument("--max-llm-calls", type=int, default=1)
    parser.add_argument("--total-max-llm-calls", type=int, default=2)
    parser.add_argument("--model", default=None)
    parser.add_argument("--provider", choices=("ollama", "openai", "anthropic"), default="ollama")
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--generation-options", type=json.loads, default=None, help="Optional JSON object of Ollama generation settings.")
    parser.add_argument(
        "--duplicate-policy", choices=("reject", "unique_features"),
        default="reject",
    )
    args = parser.parse_args(argv)
    try:
        validate_provider_arguments(args)
        args.generation_options = _validated_generation_options(args.generation_options)
    except ValueError as exc:
        parser.error(str(exc))
    from math import isfinite
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Datasets must be unique.")
    if not 2 <= len(args.seeds) <= 10 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Supply two to ten unique seeds.")
    if any(not 0 <= seed <= 2**32 - 1 for seed in args.seeds):
        parser.error("Seeds must be unsigned 32-bit integers.")
    if not 1 <= args.max_evaluations <= 1000:
        parser.error("Fit cap per strategy must be between 1 and 1000.")
    if args.search_space == "mixed" and args.max_evaluations < 2:
        parser.error("Mixed search requires at least two fits per strategy.")
    if not 1 <= args.max_llm_calls <= 10:
        parser.error("LLM-call cap per case must be between 1 and 10.")
    if not args.model.strip() or not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("A model and finite positive call timeout are required.")
    cases = len(args.datasets) * len(args.seeds)
    args.planned_fit_cap = cases * len(STRATEGIES) * args.max_evaluations
    args.planned_call_cap = cases * args.max_llm_calls
    if args.total_max_evaluations < args.planned_fit_cap:
        parser.error(f"The whole study requires a cap of {args.planned_fit_cap} fits.")
    if args.total_max_llm_calls < args.planned_call_cap:
        parser.error(f"The whole study requires a cap of {args.planned_call_cap} LLM calls.")
    return args


def summarize(cases):
    summaries = []
    for name in dict.fromkeys(case["dataset"] for case in cases):
        selected = [case for case in cases if case["dataset"] == name]
        for baseline in ("random", "mutation_only"):
            usable = [
                case for case in selected
                if case["best_f1_macro"]["llm_guided"] is not None
                and case["best_f1_macro"][baseline] is not None
            ]
            deltas = [
                case["best_f1_macro"]["llm_guided"]
                - case["best_f1_macro"][baseline]
                for case in usable
            ]
            summaries.append({
                "dataset": name,
                "baseline": baseline,
                "paired_runs": len(usable),
                "excluded_runs": len(selected) - len(usable),
                "mean_llm_minus_baseline": mean(deltas) if deltas else None,
                "sample_std_delta": stdev(deltas) if len(deltas) > 1 else None,
                "llm_wins": sum(delta > 0 for delta in deltas),
                "baseline_wins": sum(delta < 0 for delta in deltas),
                "ties": sum(delta == 0 for delta in deltas),
            })
    return summaries


def save_json(path, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as output:
        output.write(content)
    if json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError("Saved benchmark differs on JSON readback.")


def run_benchmark(args):
    llm_scheduling = getattr(args, "llm_scheduling", "legacy")
    if (
        not isinstance(llm_scheduling, str)
        or llm_scheduling not in {"legacy", "after_measured_feedback"}
    ):
        raise ValueError("Unknown LLM scheduling policy.")
    llm_feedback_format = getattr(args, "llm_feedback_format", "legacy")
    if (
        not isinstance(llm_feedback_format, str)
        or llm_feedback_format not in {"legacy", "compact"}
    ):
        raise ValueError("Unknown LLM feedback format.")
    # Preflight every case before any search or provider request.
    prepared = []
    for name in args.datasets:
        dataset = LOADERS[name](as_frame=True)
        data, labels, preparation = prepare_dataset(
            dataset.data, dataset.target, args.duplicate_policy
        )
        X, reserved_X, y, reserved_y = train_test_split(
            data, labels, test_size=0.2, random_state=42, stratify=labels
        )
        if not X.index.intersection(reserved_X.index).empty:
            raise ValueError("Development and reserved row indexes overlap.")
        for seed in args.seeds:
            assessment = assess_classification_dataset(
                X, y, validation_fraction=0.2, random_seed=seed
            )
            if assessment["status"] != "eligible_for_search":
                raise ValueError(f"{name}, seed {seed}: assessment requires review.")
            prepared.append((name, seed, X, y, len(reserved_y), preparation))

    reference = json.loads(
        Path("contracts/examples/pipeline.v1.json").read_text(encoding="utf-8")
    )
    reference["model"]["hyperparameters"]["max_iter"] = 5000
    space = (
        classification_search_space(reference, forest_random_state=42)
        if args.search_space == "mixed" else None
    )
    initial_parents = (
        [deepcopy(reference)] if space is None
        else deepcopy(space["reference_pipelines"])
    )
    space_options = {} if space is None else {"search_space": space}
    space_description = (
        None if space is None else describe_classification_search_space(space)
    )
    destination = Path("artifacts/evaluations/multidataset_llm_ablations") / str(uuid4())
    destination.mkdir(parents=True, exist_ok=False)
    cases = []
    provider = create_llm_client(args.provider, args.model, timeout_seconds=args.timeout, max_output_tokens=args.max_output_tokens, generation_options=args.generation_options)
    runtime_provenance = collect_provider_runtime_provenance(provider)
    for name, seed, X, y, reserved_rows, preparation in prepared:
        controls = {
            "numeric_columns": list(X.columns),
            "categorical_columns": [],
            "validation_fraction": 0.2,
            "random_seed": seed,
            "timeout_seconds": 30,
            "max_evaluations": args.max_evaluations,
            "search_timeout_seconds": 600,
        }
        client = GridBoundedBenchmarkClient(
            provider,
            reference, max_calls=args.max_llm_calls,
            max_call_seconds=args.timeout,
            **deepcopy(space_options),
        )
        results = {
            "random": run_random_search(
                deepcopy(reference), X.copy(deep=True), y.copy(deep=True),
                sampling_seed=seed, **deepcopy(controls), **deepcopy(space_options),
            ),
        }
        for strategy, proposal_client in (
            ("mutation_only", None), ("llm_guided", client)
        ):
            results[strategy] = run_population_search(
                deepcopy(initial_parents), X.copy(deep=True), y.copy(deep=True),
                offspring_per_parent=2, survivor_count=2,
                max_generations=10, llm_client=proposal_client,
                **(
                    {"llm_feedback_format": llm_feedback_format}
                    if strategy == "llm_guided" and llm_feedback_format != "legacy"
                    else {}
                ),
                **(
                    {"llm_scheduling": llm_scheduling}
                    if strategy == "llm_guided" and llm_scheduling != "legacy"
                    else {}
                ),
                **deepcopy(controls), **deepcopy(space_options),
            )
        scores = {}
        for strategy, result in results.items():
            if result["total_evaluations"] > args.max_evaluations:
                raise ValueError("Strategy exceeded its fit cap.")
            metrics = (
                result["best_metrics"] if strategy == "random"
                else (
                    result["survivors"][0]["metrics"]
                    if result["survivors"] else None
                )
            )
            scores[strategy] = metrics["f1_macro"] if metrics else None
        if client.model_calls > args.max_llm_calls:
            raise ValueError("Case exceeded its provider-call cap.")
        case = {
            "dataset": name,
            "joint_seed": seed,
            "outer_split_seed": 42,
            "development_rows": len(X),
            "reserved_test_rows": reserved_rows,
            "data_preparation": deepcopy(preparation),
            "reference_pipeline": deepcopy(reference),
            **(
                {} if space_description is None else {
                    "search_space": deepcopy(space_description),
                    "initial_parents": deepcopy(initial_parents),
                }
            ),
            "controls": deepcopy(controls),
            "strategies": results,
            "best_f1_macro": scores,
            "llm": {
                "runtime_provenance": deepcopy(runtime_provenance),
                "model_requested": args.model,
                **(
                    {} if llm_feedback_format == "legacy"
                    else {"feedback_format": llm_feedback_format}
                ),
                **(
                    {} if llm_scheduling == "legacy"
                    else {"scheduling_policy": llm_scheduling}
                ),
                "max_calls": args.max_llm_calls,
                "max_call_seconds": args.timeout,
                "actual_model_calls": client.model_calls,
                "calls": deepcopy(client.calls),
                "recorded_provider_seconds": sum(
                    call["duration_seconds"] for call in client.calls
                    if call["model_called"]
                ),
            },
        }
        save_json(destination / f"{name}-seed-{seed}.json", case)
        cases.append(case)
        print(name, "seed", seed, "| scores:", scores,
              "| provider calls:", client.model_calls, flush=True)

    actual_fits = sum(
        result["total_evaluations"]
        for case in cases for result in case["strategies"].values()
    )
    actual_calls = sum(case["llm"]["actual_model_calls"] for case in cases)
    if actual_fits > args.planned_fit_cap or actual_calls > args.planned_call_cap:
        raise ValueError("Whole-study cap exceeded.")
    report = {
        "schema_version": "1.0",
        "study": "multidataset_llm_search_ablation",
        "search_space_mode": args.search_space,
        **(
            {} if space_description is None
            else {"search_space": deepcopy(space_description)}
        ),
        "guidance_variant": (
            "cache_generation_exclusion_and_call_scheduling"
            if llm_scheduling == "legacy"
            else "measured_feedback_proposal_priority_and_descendant_reservation"
        ) + ("_compact_feedback_v1" if llm_feedback_format == "compact" else ""),
        **(
            {} if llm_feedback_format == "legacy"
            else {"llm_feedback_format": llm_feedback_format}
        ),
        **(
            {} if llm_scheduling == "legacy"
            else {"llm_scheduling": llm_scheduling}
        ),
        "cases": cases,
        "summaries": summarize(cases),
        "actual_fit_evaluations": actual_fits,
        "planned_fit_cap": args.planned_fit_cap,
        "total_max_evaluations": args.total_max_evaluations,
        "actual_model_calls": actual_calls,
        "planned_call_cap": args.planned_call_cap,
        "total_max_llm_calls": args.total_max_llm_calls,
        "promotion_allowed": False,
        "limitations": [
            "Seeds jointly change development splitting and search randomness.",
            "Overlapping development splits do not establish significance.",
            "Best validation scores are selected during search.",
            "Equal fit caps do not imply equal runtime or compute cost.",
            "Model digest and decoding settings are not established here.",
            "Duplicate removal defines a separate recorded dataset variant.",
            "This study does not evaluate reserved test rows.",
            "Provider validity does not establish novelty or evaluation.",
        ],
    }
    save_json(destination / "summary.json", report)
    print(json.dumps(report["summaries"], indent=2))
    print("Actual fits:", actual_fits, "| actual provider calls:", actual_calls)
    print("Saved benchmark:", destination / "summary.json")
    print("PASS: study caps respected and JSON readback matched")
    return report


def main():
    run_benchmark(parse_args())


if __name__ == "__main__":
    main()
