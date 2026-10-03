from copy import deepcopy
import json
from statistics import mean, stdev
from time import perf_counter

import pandas as pd

from backend.agents import comparison_execution as execution
from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.experiment_planner import validate_comparison_plan
from backend.ml.fingerprints import fingerprint_classification_data


def _summary(comparison, runs):
    pairs = [
        run["comparisons"][comparison]
        for run in runs
    ]
    usable = [pair for pair in pairs if pair["status"] == "completed"]
    deltas = [pair["f1_macro_delta"] for pair in usable]
    return {
        "hypothesis_id": pairs[0]["hypothesis_id"],
        "comparison": pairs[0]["comparison"],
        "converged_pairs": len(usable),
        "nonconverged_pairs": sum(
            pair["status"] == "not_converged" for pair in pairs
        ),
        "incomplete_pairs": sum(
            pair["status"] == "incomplete" for pair in pairs
        ),
        "baseline_mean_f1_macro": (
            mean(pair["baseline"]["metrics"]["f1_macro"] for pair in usable)
            if usable else None
        ),
        "candidate_mean_f1_macro": (
            mean(pair["candidate"]["metrics"]["f1_macro"] for pair in usable)
            if usable else None
        ),
        "mean_f1_macro_delta": mean(deltas) if deltas else None,
        "sample_std_f1_macro_delta": stdev(deltas) if len(deltas) > 1 else None,
        "minimum_f1_macro_delta": min(deltas) if deltas else None,
        "maximum_f1_macro_delta": max(deltas) if deltas else None,
        "candidate_wins": sum(delta > 0 for delta in deltas),
        "baseline_wins": sum(delta < 0 for delta in deltas),
        "ties": sum(delta == 0 for delta in deltas),
    }


def evaluate_repeated_comparisons(
    plan: dict,
    research: dict,
    assessment: dict,
    reference_pipeline: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    random_seeds: list[int],
    max_evaluations: int = 18,
) -> dict:
    """Evaluate fixed planned pipelines across bounded development splits."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")
    if (
        not isinstance(random_seeds, list)
        or not 2 <= len(random_seeds) <= 10
        or any(type(seed) is not int or not 0 <= seed <= 4294967295
               for seed in random_seeds)
        or len(set(random_seeds)) != len(random_seeds)
    ):
        raise ValueError("Provide two to ten unique unsigned 32-bit seeds.")
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= 60:
        raise ValueError("max_evaluations must be an integer from 1 to 60.")

    plan = deepcopy(plan)
    research = deepcopy(research)
    assessment = deepcopy(assessment)
    reference_pipeline = deepcopy(reference_pipeline)
    seeds = list(random_seeds)
    features = X.copy(deep=True)
    target = y.copy(deep=True)
    validate_comparison_plan(plan, research, assessment, reference_pipeline)

    required = len(seeds) * plan["planned_evaluations"]
    if required > max_evaluations:
        raise ValueError("The whole repeated evaluation exceeds its budget.")

    settings = plan["settings"]
    live = assess_classification_dataset(
        features, target,
        validation_fraction=settings["validation_fraction"],
        random_seed=settings["random_seed"],
    )
    if execution.memory_record_hash(live) != plan["assessment_sha256"]:
        raise ValueError("Live development assessment differs from the plan.")

    # Check every requested split before starting any worker.
    for seed in seeds:
        split_assessment = assess_classification_dataset(
            features, target,
            validation_fraction=settings["validation_fraction"],
            random_seed=seed,
        )
        if split_assessment["status"] != "eligible_for_search":
            raise ValueError(f"Development split requires review for seed {seed}.")

    fingerprint = fingerprint_classification_data(features, target)
    started = perf_counter()
    runs = []
    for seed in seeds:
        run_settings = deepcopy(settings)
        run_settings["random_seed"] = seed
        pairs = []
        for comparison in plan["comparisons"]:
            evaluations = {
                role: execution._evaluate(
                    comparison[role], features, target,
                    run_settings, plan["timeout_seconds"],
                )
                for role in ("baseline", "candidate")
            }
            baseline = evaluations["baseline"]
            candidate = evaluations["candidate"]
            completed = all(
                evaluation["status"] == "completed"
                for evaluation in evaluations.values()
            )
            converged = completed and all(
                evaluation["converged"]
                for evaluation in evaluations.values()
            )
            pairs.append({
                "hypothesis_id": comparison["hypothesis_id"],
                "comparison": comparison["comparison"],
                "status": (
                    "completed" if converged else
                    "not_converged" if completed else "incomplete"
                ),
                **evaluations,
                "f1_macro_delta": (
                    candidate["metrics"]["f1_macro"]
                    - baseline["metrics"]["f1_macro"]
                    if completed else None
                ),
            })
        completed_count = sum(
            pair[role]["status"] == "completed"
            for pair in pairs for role in ("baseline", "candidate")
        )
        runs.append({
            "random_seed": seed,
            "attempted_evaluations": plan["planned_evaluations"],
            "completed_evaluations": completed_count,
            "failed_evaluations": plan["planned_evaluations"] - completed_count,
            "comparisons": pairs,
        })

    result = {
        "schema_version": "1.0",
        "agent": "ml_engineer",
        "evaluation": "repeated_development_holdout",
        "plan_sha256": execution.memory_record_hash(plan),
        "plan": deepcopy(plan),
        "development_fingerprint": deepcopy(fingerprint),
        "random_seeds": seeds,
        "max_evaluations": max_evaluations,
        "attempted_evaluations": required,
        "completed_evaluations": sum(
            run["completed_evaluations"] for run in runs
        ),
        "failed_evaluations": sum(run["failed_evaluations"] for run in runs),
        "runs": runs,
        "summaries": [
            _summary(index, runs) for index in range(len(plan["comparisons"]))
        ],
        "duration_seconds": perf_counter() - started,
        "promotion_allowed": False,
        "limitations": [
            "Overlapping development splits are not independent experiments.",
            "Summary metrics include only pairs where both fits converged.",
            "Excluded fits can bias the reported summary; inspect coverage.",
            "Split seeds vary; pipeline parameters and model seeds remain fixed.",
            "Candidates selected on development data can retain selection bias.",
            "These summaries establish neither significance nor generalization.",
            "Research narrative accuracy is not certified by evaluation.",
        ],
    }
    json.dumps(result, allow_nan=False)
    return result
