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
) -> dict:
    """Propose, measure, and select one classification candidate."""
    candidate = propose_pipeline(client, current, objective)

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
    }
