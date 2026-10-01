import json
from copy import deepcopy

import pandas as pd

from backend.ai.evolution import select_better_pipeline
from backend.ai.interfaces import LLMClient
from backend.ai.proposals import propose_pipeline
from backend.experiments.worker import evaluate_with_timeout


def run_evolution_round(
    client: LLMClient,
    current: dict,
    objective: str,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float,
    random_seed: int,
    timeout_seconds: float,
    seen_candidates: set[str] | None = None,
) -> dict:
    """Propose, measure, and select one classification candidate."""
    candidate = propose_pipeline(client, current, objective)
    candidate_key = json.dumps(candidate, sort_keys=True)
    if seen_candidates is not None:
        if candidate_key in seen_candidates:
            return {
                "candidate": candidate,
                "comparison": None,
                "selection": {
                    "pipeline": deepcopy(current),
                    "accepted": False,
                    "f1_macro_gain": None,
                },
                "status": "skipped_duplicate",
            }
        seen_candidates.add(candidate_key)

    evaluation_options = {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "validation_fraction": validation_fraction,
        "random_seed": random_seed,
        "timeout_seconds": timeout_seconds,
    }
    current_metrics = evaluate_with_timeout(
        current, X, y, **evaluation_options
    )
    candidate_metrics = evaluate_with_timeout(
        candidate, X, y, **evaluation_options
    )

    comparison = {
        "baseline_metrics": current_metrics,
        "candidate_metrics": candidate_metrics,
        "f1_macro_delta": (
            candidate_metrics["f1_macro"] - current_metrics["f1_macro"]
        ),
        "random_seed": random_seed,
        "validation_fraction": validation_fraction,
    }
    selection = select_better_pipeline(current, candidate, comparison)
    return {
        "candidate": candidate,
        "comparison": comparison,
        "selection": selection,
        "status": "evaluated",
    }


def run_evolution_search(
    client: LLMClient,
    initial_pipeline: dict,
    objective: str,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float,
    random_seed: int,
    timeout_seconds: float,
    max_rounds: int,
) -> dict:
    """Run a limited number of proposal, evaluation, and selection rounds."""
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int):
        raise ValueError("max_rounds must be a positive integer.")
    if max_rounds < 1:
        raise ValueError("max_rounds must be a positive integer.")

    best = initial_pipeline
    history = []
    seen_candidates = {json.dumps(initial_pipeline, sort_keys=True)}
    for round_number in range(1, max_rounds + 1):
        round_objective = objective
        if history:
            previous = [
                {
                    "pipeline": entry["candidate"],
                    "f1_macro_gain": entry["selection"]["f1_macro_gain"],
                }
                for entry in history[-5:]
            ]
            round_objective = " ".join((
                objective,
                "Previously proposed pipelines and their macro F1 gains:",
                json.dumps(previous, sort_keys=True),
                "Propose a different valid configuration.",
            ))

        result = run_evolution_round(
            client,
            best,
            round_objective,
            X,
            y,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
            validation_fraction=validation_fraction,
            random_seed=random_seed,
            timeout_seconds=timeout_seconds,
            seen_candidates=seen_candidates,
        )
        best = result["selection"]["pipeline"]
        history.append({"round": round_number, **result})

    return {"best_pipeline": best, "history": history}
