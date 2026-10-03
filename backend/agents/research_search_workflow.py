from __future__ import annotations

from copy import deepcopy
from math import isfinite

import pandas as pd

from backend.agents.comparison_supervisor import run_comparison_supervisor
from backend.agents.critic_guided_search import run_critic_guided_population_search
from backend.ai.interfaces import LLMClient
from backend.evolution.critic_provenance import (
    build_critic_guided_search_record,
    load_critic_guided_search_record,
    save_critic_guided_search_record,
)
from backend.evolution.storage import LocalSearchStore
from backend.memory.storage import LocalMemoryStore


def run_research_search_workflow(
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
    total_max_evaluations: int = 12,
    comparison_max_evaluations: int = 6,
    search_max_evaluations: int = 6,
    max_hypotheses: int = 1,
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
    """Run one persisted comparison phase followed by bounded mutation search."""
    if not isinstance(search_store, LocalSearchStore):
        raise ValueError("A local search store is required.")
    for name, value in (
        ("total_max_evaluations", total_max_evaluations),
        ("search_max_evaluations", search_max_evaluations),
        ("offspring_per_parent", offspring_per_parent),
        ("survivor_count", survivor_count),
        ("max_generations", max_generations),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if (
        type(comparison_max_evaluations) is not int
        or not 2 <= comparison_max_evaluations <= 6
    ):
        raise ValueError("comparison_max_evaluations must be an integer from 2 to 6.")
    if comparison_max_evaluations + search_max_evaluations > total_max_evaluations:
        raise ValueError("Phase budgets exceed the total evaluation budget.")
    if (
        isinstance(search_timeout_seconds, bool)
        or not isinstance(search_timeout_seconds, (int, float))
        or not isfinite(search_timeout_seconds)
        or search_timeout_seconds <= 0
    ):
        raise ValueError("search_timeout_seconds must be positive and finite.")

    features = X.copy(deep=True) if isinstance(X, pd.DataFrame) else X
    target = y.copy(deep=True) if isinstance(y, pd.Series) else y
    cycle = run_comparison_supervisor(
        features,
        target,
        deepcopy(reference_pipeline),
        client,
        assessment_store=assessment_store,
        comparison_store=comparison_store,
        dataset_version_id=dataset_version_id,
        evaluation_protocol_id=evaluation_protocol_id,
        objective=objective,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
        max_records=max_memory_records,
        max_evaluations=comparison_max_evaluations,
        max_hypotheses=max_hypotheses,
        timeout_seconds=timeout_seconds,
        research_timeout_seconds=research_timeout_seconds,
        minimum_absolute_delta=minimum_absolute_delta,
    )
    comparison = deepcopy(cycle["comparison_record"])
    review = deepcopy(cycle["critic_review"])
    comparison_evaluations = comparison["result"]["attempted_evaluations"]
    conclusive = {
        "candidate_better_on_holdout",
        "baseline_better_on_holdout",
        "no_material_difference",
    }
    if not any(entry["outcome"] in conclusive for entry in review["reviews"]):
        return {
            "status": "review_required",
            "stop_reason": "no_conclusive_comparison",
            "comparison_cycle": deepcopy(cycle),
            "guided_search": None,
            "search_record": None,
            "saved_search_path": None,
            "total_evaluations": comparison_evaluations,
            "total_max_evaluations": total_max_evaluations,
            "promotion_allowed": False,
        }

    guided = run_critic_guided_population_search(
        comparison,
        review,
        features,
        target,
        assessment_store=assessment_store,
        offspring_per_parent=offspring_per_parent,
        survivor_count=survivor_count,
        max_generations=max_generations,
        max_evaluations=search_max_evaluations,
        timeout_seconds=timeout_seconds,
        search_timeout_seconds=search_timeout_seconds,
        max_memory_records=max_memory_records,
    )
    configuration = {
        **deepcopy(comparison["plan"]["settings"]),
        "offspring_per_parent": offspring_per_parent,
        "survivor_count": survivor_count,
        "max_generations": max_generations,
        "max_evaluations": search_max_evaluations,
        "timeout_seconds": timeout_seconds,
        "search_timeout_seconds": search_timeout_seconds,
        "llm_enabled": False,
    }
    record = build_critic_guided_search_record(
        guided,
        configuration=configuration,
        assessment_store=assessment_store,
        comparison_store=comparison_store,
    )
    saved_path = save_critic_guided_search_record(
        record,
        search_store,
        assessment_store=assessment_store,
        comparison_store=comparison_store,
    )
    persisted = load_critic_guided_search_record(
        record["search_id"],
        search_store,
        assessment_store=assessment_store,
        comparison_store=comparison_store,
    )
    if persisted != record:
        raise ValueError("Saved search changed during readback.")
    total = comparison_evaluations + persisted["result"]["total_evaluations"]
    if total > total_max_evaluations:
        raise ValueError("Workflow exceeded its total evaluation budget.")

    return {
        "status": "review_required",
        "stop_reason": persisted["result"]["stop_reason"],
        "comparison_cycle": deepcopy(cycle),
        "guided_search": deepcopy(guided),
        "search_record": deepcopy(persisted),
        "saved_search_path": str(saved_path),
        "total_evaluations": total,
        "total_max_evaluations": total_max_evaluations,
        "promotion_allowed": False,
    }
