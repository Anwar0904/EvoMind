from __future__ import annotations

from copy import deepcopy
from math import isfinite

import pandas as pd

from backend.agents.research_search_workflow import run_research_search_workflow
from backend.ai.interfaces import LLMClient
from backend.evolution.storage import LocalSearchStore
from backend.memory.storage import LocalMemoryStore


def run_adaptive_supervisor(
    X: pd.DataFrame,
    y: pd.Series,
    reference_pipeline: dict,
    client: LLMClient,
    *,
    assessment_store: LocalMemoryStore,
    comparison_store: LocalMemoryStore,
    search_store: LocalSearchStore,
    dataset_version_id: str,
    evaluation_protocol_id: str,
    total_max_evaluations: int = 16,
    max_cycles: int = 3,
    patience: int = 1,
    minimum_improvement: float = 0.001,
    comparison_max_evaluations: int = 2,
    search_max_evaluations: int = 6,
    offspring_per_parent: int = 1,
    survivor_count: int = 1,
    max_generations: int = 2,
    timeout_seconds: float = 30,
    search_timeout_seconds: float = 120,
    research_timeout_seconds: float | None = None,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
    minimum_absolute_delta: float = 0.01,
    objective: str = "Improve validation macro F1",
    max_memory_records: int = 1000,
) -> dict:
    """Repeat bounded research/search cycles using measured holdout feedback."""
    for name, value in (
        ("total_max_evaluations", total_max_evaluations),
        ("max_cycles", max_cycles),
        ("patience", patience),
        ("search_max_evaluations", search_max_evaluations),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if (
        type(comparison_max_evaluations) is not int
        or not 2 <= comparison_max_evaluations <= 6
    ):
        raise ValueError("comparison_max_evaluations must be between 2 and 6.")
    if total_max_evaluations < comparison_max_evaluations + 1:
        raise ValueError("Total budget must cover comparisons and at least one search evaluation.")
    if (
        isinstance(minimum_improvement, bool)
        or not isinstance(minimum_improvement, (int, float))
        or not isfinite(minimum_improvement)
        or not 0 <= minimum_improvement <= 1
    ):
        raise ValueError("minimum_improvement must be finite and between zero and one.")
    if (
        not isinstance(objective, str)
        or not objective.strip()
        or len(objective) > 200
    ):
        raise ValueError("Adaptive objective must contain 1 to 200 characters.")
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")

    features = X.copy(deep=True)
    target = y.copy(deep=True)
    reference = deepcopy(reference_pipeline)
    cycles = []
    total = 0
    stale_cycles = 0
    best = None
    best_logistic = None
    feedback = None
    stop_reason = "max_cycles"

    for cycle_number in range(1, max_cycles + 1):
        remaining = total_max_evaluations - total
        if remaining < comparison_max_evaluations + 1:
            stop_reason = "insufficient_remaining_budget"
            break
        search_budget = min(
            search_max_evaluations, remaining - comparison_max_evaluations
        )
        cycle_objective = objective
        if feedback is not None:
            cycle_objective += (
                f" Previous cycle best measured validation macro F1: "
                f"{feedback['f1_macro']:.6f}; model: {feedback['model']}. "
                "Use this holdout observation to propose one supported comparison. "
                "It does not establish generalization."
            )

        cycle = run_research_search_workflow(
            features.copy(deep=True),
            target.copy(deep=True),
            deepcopy(reference),
            client,
            assessment_store=assessment_store,
            comparison_store=comparison_store,
            search_store=search_store,
            dataset_version_id=dataset_version_id,
            evaluation_protocol_id=evaluation_protocol_id,
            total_max_evaluations=remaining,
            comparison_max_evaluations=comparison_max_evaluations,
            search_max_evaluations=search_budget,
            max_hypotheses=1,
            offspring_per_parent=offspring_per_parent,
            survivor_count=survivor_count,
            max_generations=max_generations,
            timeout_seconds=timeout_seconds,
            search_timeout_seconds=search_timeout_seconds,
            research_timeout_seconds=research_timeout_seconds,
            validation_fraction=validation_fraction,
            random_seed=random_seed,
            minimum_absolute_delta=minimum_absolute_delta,
            objective=cycle_objective,
            max_memory_records=max_memory_records,
        )
        used = cycle["total_evaluations"]
        if type(used) is not int or not 0 < used <= min(
            remaining, comparison_max_evaluations + search_budget
        ):
            raise ValueError("Cycle reported an invalid evaluation count.")
        total += used
        entry = {
            "cycle": cycle_number,
            "reference_pipeline": deepcopy(reference),
            "research_objective": cycle_objective,
            "search_evaluation_budget": search_budget,
            "evaluations": used,
            "cumulative_evaluations": total,
            "workflow": deepcopy(cycle),
        }
        cycles.append(entry)
        if cycle["search_record"] is None:
            stop_reason = "no_conclusive_comparison"
            break

        survivors = cycle["search_record"]["result"]["survivors"]
        eligible = [
            survivor for survivor in survivors
            if survivor["converged"] is True
        ]
        if not eligible:
            raise ValueError("Completed search has no converged survivor.")
        measured_best = max(
            eligible, key=lambda survivor: survivor["metrics"]["f1_macro"]
        )
        score = measured_best["metrics"]["f1_macro"]
        previous_score = None if best is None else best["metrics"]["f1_macro"]
        material_improvement = (
            previous_score is None or score > previous_score + minimum_improvement
        )
        if previous_score is None or score > previous_score:
            best = deepcopy(measured_best)
        stale_cycles = 0 if material_improvement else stale_cycles + 1
        entry["material_improvement"] = material_improvement
        entry["stale_cycles"] = stale_cycles

        logistic_survivors = [
            survivor for survivor in eligible
            if survivor["pipeline"]["model"]["name"] == "logistic_regression"
        ]
        if logistic_survivors:
            logistic = max(
                logistic_survivors,
                key=lambda survivor: survivor["metrics"]["f1_macro"],
            )
            if (
                best_logistic is None
                or logistic["metrics"]["f1_macro"]
                > best_logistic["metrics"]["f1_macro"]
            ):
                best_logistic = deepcopy(logistic)
                reference = deepcopy(logistic["pipeline"])
        feedback = {
            "f1_macro": score,
            "model": measured_best["pipeline"]["model"]["name"],
        }
        if total >= total_max_evaluations:
            stop_reason = "evaluation_budget"
            break
        if stale_cycles >= patience:
            stop_reason = "patience"
            break

    return {
        "status": "review_required",
        "stop_reason": stop_reason,
        "cycles": deepcopy(cycles),
        "completed_cycles": len(cycles),
        "total_evaluations": total,
        "total_max_evaluations": total_max_evaluations,
        "best_observed": deepcopy(best),
        "best_logistic_reference": deepcopy(best_logistic),
        "next_reference_pipeline": deepcopy(reference),
        "promotion_allowed": False,
        "limitations": [
            "Repeated adaptive selection on one holdout can overfit validation data.",
            "Observed improvements do not establish significance or generalization.",
            "Research narrative accuracy requires factual review.",
            "Planning currently requires a logistic regression reference.",
            "Cycle comparison and search records are persisted; this summary is not.",
        ],
    }
