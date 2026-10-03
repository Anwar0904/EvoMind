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


ROOT = Path(__file__).resolve().parents[1]
LOADERS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}


def prepare_dataset(data, target, duplicate_policy):
    """Apply an explicit benchmark variant before reserving test rows."""
    if duplicate_policy not in ("reject", "unique_features"):
        raise ValueError("Unknown duplicate policy.")
    if not data.index.equals(target.index):
        raise ValueError("Feature and target indexes must match.")
    features = data.copy(deep=True)
    labels = target.copy(deep=True)
    original_rows = len(features)
    if duplicate_policy == "unique_features":
        target_column = "__benchmark_target__"
        while target_column in features.columns:
            target_column += "_"
        combined = features.copy(deep=True)
        combined[target_column] = labels
        counts = combined.groupby(
            list(features.columns), dropna=False, sort=False
        )[target_column].nunique(dropna=False)
        if (counts > 1).any():
            raise ValueError("Repeated feature rows have conflicting labels.")
        keep = ~features.duplicated(keep="first")
        features = features.loc[keep].copy(deep=True)
        labels = labels.loc[keep].copy(deep=True)
    return features, labels, {
        "duplicate_policy": duplicate_policy,
        "original_rows": original_rows,
        "retained_rows": len(features),
        "removed_feature_duplicates": original_rows - len(features),
    }


def summarize(cases):
    summaries = []
    for name in dict.fromkeys(case["dataset"] for case in cases):
        selected = [case for case in cases if case["dataset"] == name]
        usable = [
            case for case in selected
            if case["random_best_f1_macro"] is not None
            and case["evolutionary_best_f1_macro"] is not None
        ]
        deltas = [
            case["evolutionary_best_f1_macro"] - case["random_best_f1_macro"]
            for case in usable
        ]
        summaries.append({
            "dataset": name,
            "paired_runs": len(usable),
            "excluded_runs": len(selected) - len(usable),
            "random_mean_best_f1_macro": (
                mean(case["random_best_f1_macro"] for case in usable)
                if usable else None
            ),
            "evolutionary_mean_best_f1_macro": (
                mean(case["evolutionary_best_f1_macro"] for case in usable)
                if usable else None
            ),
            "mean_evolutionary_minus_random": mean(deltas) if deltas else None,
            "sample_std_delta": stdev(deltas) if len(deltas) > 1 else None,
            "evolutionary_wins": sum(delta > 0 for delta in deltas),
            "random_wins": sum(delta < 0 for delta in deltas),
            "ties": sum(delta == 0 for delta in deltas),
        })
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", nargs="+", choices=tuple(LOADERS),
        default=list(LOADERS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 23, 42])
    parser.add_argument("--max-evaluations", type=int, default=8)
    parser.add_argument("--total-max-evaluations", type=int, default=144)
    parser.add_argument(
        "--duplicate-policy", choices=("reject", "unique_features"),
        default="reject",
    )
    args = parser.parse_args()
    if len(args.datasets) != len(set(args.datasets)):
        parser.error("Dataset names must be unique.")
    if (
        not 2 <= len(args.seeds) <= 10
        or len(args.seeds) != len(set(args.seeds))
        or any(not 0 <= seed <= 4294967295 for seed in args.seeds)
    ):
        parser.error("Provide two to ten unique unsigned 32-bit seeds.")
    if not 1 <= args.max_evaluations <= 1000:
        parser.error("Per-strategy evaluation budget must be from 1 to 1000.")
    required = len(args.datasets) * len(args.seeds) * 2 * args.max_evaluations
    if args.total_max_evaluations < required:
        parser.error(f"The whole benchmark requires a cap of {required} fits.")

    reference = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text(
            encoding="utf-8"
        )
    )
    reference["model"]["hyperparameters"]["max_iter"] = 5000

    # Preflight all dataset/split combinations before fitting any model.
    prepared = {}
    for name in args.datasets:
        dataset = LOADERS[name](as_frame=True)
        data, labels, transformation = prepare_dataset(
            dataset.data, dataset.target, args.duplicate_policy
        )
        print(name, "data preparation:", transformation, flush=True)
        X, X_test, y, y_test = train_test_split(
            data, labels,
            test_size=0.2, random_state=42, stratify=labels,
        )
        assert set(X.index).isdisjoint(X_test.index)
        for seed in args.seeds:
            assessment = assess_classification_dataset(
                X, y, validation_fraction=0.2, random_seed=seed
            )
            if assessment["status"] != "eligible_for_search":
                raise ValueError(f"{name}, seed {seed}: assessment requires review.")
        prepared[name] = (X, y, len(X_test), transformation)

    run_id = str(uuid4())
    directory = ROOT / "artifacts" / "evaluations" / "benchmarks" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    cases = []
    for name in args.datasets:
        X, y, reserved_rows, transformation = prepared[name]
        for seed in args.seeds:
            controls = {
                "numeric_columns": list(X.columns),
                "categorical_columns": [],
                "validation_fraction": 0.2,
                "random_seed": seed,
                "timeout_seconds": 30,
                "max_evaluations": args.max_evaluations,
                "search_timeout_seconds": 120,
            }
            random_result = run_random_search(
                deepcopy(reference), X.copy(deep=True), y.copy(deep=True),
                sampling_seed=seed, **controls,
            )
            evolutionary_result = run_population_search(
                [deepcopy(reference)], X.copy(deep=True), y.copy(deep=True),
                offspring_per_parent=2, survivor_count=2,
                max_generations=10, llm_client=None, **controls,
            )
            for result in (random_result, evolutionary_result):
                assert 0 <= result["total_evaluations"] <= args.max_evaluations

            random_score = (
                random_result["best_metrics"]["f1_macro"]
                if random_result["best_metrics"] else None
            )
            survivors = evolutionary_result["survivors"]
            evolutionary_score = (
                survivors[0]["metrics"]["f1_macro"] if survivors else None
            )
            case = {
                "dataset": name,
                "dataset_variant": (
                    name + "_unique_features"
                    if args.duplicate_policy == "unique_features" else name
                ),
                "data_preparation": deepcopy(transformation),
                "run_seed": seed,
                "development_rows": len(X),
                "reserved_test_rows": reserved_rows,
                "outer_split_seed": 42,
                "reference_pipeline": deepcopy(reference),
                "controls": deepcopy(controls),
                "random_best_f1_macro": random_score,
                "evolutionary_best_f1_macro": evolutionary_score,
                "random_search": random_result,
                "evolutionary_search": evolutionary_result,
            }
            destination = directory / f"{name}-seed-{seed}.json"
            with destination.open("x", encoding="utf-8") as handle:
                json.dump(case, handle, indent=2, allow_nan=False)
                handle.write("\n")
            assert json.loads(destination.read_text(encoding="utf-8")) == case
            cases.append(case)
            print(
                name, "seed", seed,
                "| random", random_score,
                "| evolutionary", evolutionary_score,
                "| fits", random_result["total_evaluations"],
                evolutionary_result["total_evaluations"],
                flush=True,
            )

    actual = sum(
        case[strategy]["total_evaluations"]
        for case in cases
        for strategy in ("random_search", "evolutionary_search")
    )
    assert actual <= required <= args.total_max_evaluations
    report = {
        "schema_version": "1.0",
        "benchmark_id": run_id,
        "datasets": args.datasets,
        "run_seeds": args.seeds,
        "duplicate_policy": args.duplicate_policy,
        "per_strategy_evaluation_cap": args.max_evaluations,
        "planned_evaluation_cap": required,
        "total_max_evaluations": args.total_max_evaluations,
        "actual_evaluations": actual,
        "cases": cases,
        "summaries": summarize(cases),
        "promotion_allowed": False,
        "limitations": [
            "Run seeds vary both development splits and search randomness.",
            "Unique-feature variants alter the dataset and its empirical weighting.",
            "Matching feature rows do not prove that source entities are identical.",
            "Reserved test sets are excluded from assessment and search.",
            "Equal evaluation caps need not yield equal actual counts.",
            "Only runs with converged champions on both sides enter summaries.",
            "Overlapping development holdouts are dependent.",
            "These descriptive results do not establish statistical significance.",
            "The benchmark contains no LLM-guided search strategy.",
        ],
    }
    destination = directory / "summary.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    assert json.loads(destination.read_text(encoding="utf-8")) == report
    print("\nSummaries:")
    print(json.dumps(report["summaries"], indent=2))
    print("Actual evaluations:", actual)
    print("Planned evaluation cap:", required)
    print("Saved benchmark:", destination)
    print("PASS: benchmark respected budgets and JSON readback matched")


if __name__ == "__main__":
    main()
