import argparse
from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.data_scientist import assess_classification_dataset
from backend.evolution.random_search import run_random_search
from backend.evolution.search import run_population_search
from backend.ai.llm_provenance import collect_provider_runtime_provenance
from backend.ai.ollama import _validated_generation_options
from backend.ai.factory import create_llm_client, validate_provider_arguments


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--provider", choices=("ollama", "openai", "anthropic"), default="ollama")
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--generation-options", type=json.loads, default=None, help="Optional JSON object of Ollama generation settings.")
    parser.add_argument("--max-llm-calls", type=int, default=2)
    args = parser.parse_args()
    try:
        validate_provider_arguments(args)
        args.generation_options = _validated_generation_options(args.generation_options)
    except ValueError as exc:
        parser.error(str(exc))
    dataset = load_breast_cancer(as_frame=True)
    X, X_test, y, y_test = train_test_split(
        dataset.data, dataset.target,
        test_size=0.2, random_state=42, stratify=dataset.target,
    )
    assert set(X.index).isdisjoint(X_test.index)
    reference = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text(
            encoding="utf-8"
        )
    )
    reference["model"]["hyperparameters"]["max_iter"] = 5000
    assessment = assess_classification_dataset(
        X, y, validation_fraction=0.2, random_seed=42
    )
    assert assessment["status"] == "eligible_for_search"
    controls = {
        "numeric_columns": list(X.columns),
        "categorical_columns": [],
        "validation_fraction": 0.2,
        "random_seed": 42,
        "timeout_seconds": 30,
        "max_evaluations": 8,
        "search_timeout_seconds": 120,
    }


    from backend.ai.benchmark_client import GridBoundedBenchmarkClient
    from backend.ai.ollama import OllamaClient

    controls["search_timeout_seconds"] = 600
    provider = create_llm_client(args.provider, args.model, timeout_seconds=args.timeout, max_output_tokens=args.max_output_tokens, generation_options=args.generation_options)
    runtime_provenance = collect_provider_runtime_provenance(provider)
    client = GridBoundedBenchmarkClient(
        provider,
        reference, max_calls=args.max_llm_calls,
        max_call_seconds=args.timeout,
    )
    print("Model requested:", args.model, flush=True)
    print("Fit cap per strategy:", controls["max_evaluations"], flush=True)
    print("LLM call cap:", client.max_calls, flush=True)

    random_result = run_random_search(
        deepcopy(reference), X.copy(deep=True), y.copy(deep=True),
        sampling_seed=42, **controls,
    )
    print("Random search finished.", flush=True)
    mutation_result = run_population_search(
        [deepcopy(reference)], X.copy(deep=True), y.copy(deep=True),
        offspring_per_parent=2, survivor_count=2,
        max_generations=10, llm_client=None, **controls,
    )
    print("Mutation-only search finished.", flush=True)
    guided_result = run_population_search(
        [deepcopy(reference)], X.copy(deep=True), y.copy(deep=True),
        offspring_per_parent=2, survivor_count=2,
        max_generations=10, llm_client=client, **controls,
    )

    strategies = {
        "random": random_result,
        "mutation_only": mutation_result,
        "llm_guided": guided_result,
    }
    scores = {}
    for name, result in strategies.items():
        assert result["total_evaluations"] <= controls["max_evaluations"]
        if name == "random":
            metrics = result["best_metrics"]
        else:
            survivors = result["survivors"]
            metrics = survivors[0]["metrics"] if survivors else None
        scores[name] = metrics["f1_macro"] if metrics else None
        print(
            name, "| fits:", result["total_evaluations"],
            "| best macro F1:", scores[name],
            "| stop:", result["stop_reason"],
            flush=True,
        )
    assert 0 < client.model_calls <= client.max_calls
    total = sum(result["total_evaluations"] for result in strategies.values())
    assert total <= 24

    report = {
        "schema_version": "1.0",
        "study": "grid_bounded_llm_search_ablation",
        "guidance_variant": "best_recent_failures_cache_and_generation_exclusion",
        "dataset": "breast_cancer",
        "outer_split_seed": 42,
        "run_seed": 42,
        "reference_pipeline": deepcopy(reference),
        "controls": deepcopy(controls),
        "strategies": strategies,
        "best_validation_f1_macro": scores,
        "actual_fit_evaluations": total,
        "total_fit_cap": 24,
        "llm": {
            "runtime_provenance": deepcopy(runtime_provenance),
            "model_requested": args.model,
            "max_calls": client.max_calls,
            "actual_model_calls": client.model_calls,
            "max_call_seconds": client.max_call_seconds,
            "calls": deepcopy(client.calls),
            "total_recorded_call_seconds": sum(
                call["duration_seconds"] for call in client.calls
                if call["model_called"]
            ),
            "valid_grid_proposals": sum(
                call["status"] == "valid_grid_proposal" for call in client.calls
            ),
            "failed_or_rejected_calls": sum(
                call["status"] == "failed_or_rejected" for call in client.calls
            ),
        },
        "promotion_allowed": False,
        "limitations": [
            "This pilot uses one dataset and one joint split/search seed.",
            "LLM guidance is restricted to the same logistic regression grid.",
            "Valid proposals can duplicate existing candidates.",
            "LLM calls add latency beyond model-fit cost.",
            "The local model digest and decoding determinism are not established.",
            "Selected development scores do not establish generalization.",
        ],
    }
    destination = (
        ROOT / "artifacts" / "evaluations" / "llm_ablations"
        / f"{uuid4()}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    assert json.loads(destination.read_text(encoding="utf-8")) == report

    print("Actual model calls:", client.model_calls)
    print("Valid grid proposals:", report["llm"]["valid_grid_proposals"])
    print("Failed or rejected calls:", report["llm"]["failed_or_rejected_calls"])
    print("Recorded LLM seconds:", report["llm"]["total_recorded_call_seconds"])
    print("Actual fit evaluations:", total)
    print("Saved ablation:", destination)
    print("Reserved test rows:", len(X_test))
    print("PASS: fit and model-call caps respected; JSON readback matched")


if __name__ == "__main__":
    main()
