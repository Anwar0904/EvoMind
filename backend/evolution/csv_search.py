from backend.ml.selection_metrics import resolve_metric
from copy import deepcopy
from math import isfinite
from pathlib import Path

from backend.ai.benchmark_client import GridBoundedBenchmarkClient
from backend.data.csv_preparation import prepare_classification_csv
from backend.evolution.random_search import run_random_search
from backend.evolution.search import run_population_search
from backend.evolution.search_space import (
    CSV_GRID,
    classification_search_space,
    describe_classification_search_space,
)


def run_csv_classification_search(
    path: str | Path,
    reference: dict,
    *,
    target_column: str,
    numeric_columns: list[str],
    strategy: str = "mutation_only",
    max_evaluations: int = 8,
    timeout_seconds: float = 30,
    search_timeout_seconds: float = 120,
    test_fraction: float = 0.2,
    test_seed: int = 42,
    validation_fraction: float = 0.2,
    validation_seed: int = 17,
    sampling_seed: int = 17,
    grid_name: str = CSV_GRID,
    llm_client=None,
    max_llm_calls: int = 1,
    max_call_seconds: float = 60,
    llm_scheduling: str = "legacy",
    llm_feedback_format: str = "legacy",
    selection_metric: str = "f1_macro",
) -> dict:
    """Run one bounded strategy using eligible CSV development data only."""
    selection_metric = resolve_metric("classification", selection_metric)
    if (
        not isinstance(llm_scheduling, str)
        or llm_scheduling not in {"legacy", "after_measured_feedback"}
    ):
        raise ValueError("Unknown LLM scheduling policy.")
    if llm_scheduling != "legacy" and strategy != "llm_guided":
        raise ValueError("Measured-feedback scheduling requires llm_guided.")
    if (
        not isinstance(llm_feedback_format, str)
        or llm_feedback_format not in {"legacy", "compact"}
    ):
        raise ValueError("Unknown LLM feedback format.")
    if llm_feedback_format != "legacy" and strategy != "llm_guided":
        raise ValueError("Compact feedback requires llm_guided.")
    strategies = {"random", "mutation_only", "llm_guided"}
    if strategy not in strategies:
        raise ValueError("Unknown CSV search strategy.")
    if type(max_evaluations) is not int or not 2 <= max_evaluations <= 1000:
        raise ValueError("Mixed search requires a fit cap from 2 to 1000.")
    if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**32:
        raise ValueError("Sampling seed must be an unsigned 32-bit integer.")
    for value in (timeout_seconds, search_timeout_seconds, max_call_seconds):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError("Timeouts must be positive finite numbers.")
    if type(max_llm_calls) is not int or not 1 <= max_llm_calls <= 10:
        raise ValueError("The LLM-call cap must be from 1 to 10.")
    if strategy == "llm_guided":
        if not callable(getattr(llm_client, "generate", None)):
            raise ValueError("LLM-guided search requires a provider client.")
    elif llm_client is not None:
        raise ValueError("Provide a client only for LLM-guided search.")

    space = classification_search_space(reference, forest_random_state=42, grid_name=grid_name)
    prepared = prepare_classification_csv(
        path,
        target_column=target_column,
        numeric_columns=numeric_columns,
        test_fraction=test_fraction,
        test_seed=test_seed,
        validation_fraction=validation_fraction,
        validation_seed=validation_seed,
    )
    status = prepared.assessment["status"]
    if status != "eligible_for_search":
        raise ValueError(f"CSV development assessment requires review: {status}")

    features = prepared.assessment["feature_recommendations"]
    controls = {
        "numeric_columns": list(features["numeric_columns"]),
        "categorical_columns": list(features["categorical_columns"]),
        "validation_fraction": validation_fraction,
        "random_seed": validation_seed,
        "timeout_seconds": timeout_seconds,
        "max_evaluations": max_evaluations,
        **({} if selection_metric == "f1_macro" else {"selection_metric": selection_metric}),
        "search_timeout_seconds": search_timeout_seconds,
    }
    bounded_client = None
    if strategy == "llm_guided":
        bounded_client = GridBoundedBenchmarkClient(
            llm_client,
            deepcopy(reference),
            max_calls=max_llm_calls,
            max_call_seconds=max_call_seconds,
            search_space=deepcopy(space),
        )

    X = prepared.X_development.copy(deep=True)
    y = prepared.y_development.copy(deep=True)
    if strategy == "random":
        result = run_random_search(
            deepcopy(reference), X, y,
            sampling_seed=sampling_seed,
            search_space=deepcopy(space),
            **deepcopy(controls),
        )
    else:
        result = run_population_search(
            deepcopy(space["reference_pipelines"]), X, y,
            offspring_per_parent=2,
            survivor_count=2,
            max_generations=10,
            llm_client=bounded_client,
            **(
                {} if llm_feedback_format == "legacy"
                else {"llm_feedback_format": llm_feedback_format}
            ),
            **(
                {} if llm_scheduling == "legacy"
                else {"llm_scheduling": llm_scheduling}
            ),
            search_space=deepcopy(space),
            **deepcopy(controls),
        )

    fits = result["total_evaluations"]
    if type(fits) is not int or not 0 <= fits <= max_evaluations:
        raise ValueError("Search returned an invalid fit count.")
    calls = 0 if bounded_client is None else bounded_client.model_calls
    if calls > max_llm_calls:
        raise ValueError("Search exceeded its provider-call cap.")

    return {
        "schema_version": "1.0",
        "mode": "bounded_csv_classification_search",
        **({} if selection_metric == "f1_macro" else {
            "selection_metric": selection_metric, "selection_direction": "maximize"}),
        "strategy": strategy,
        "data_provenance": deepcopy(prepared.provenance),
        "development_assessment": deepcopy(prepared.assessment),
        "search_space": describe_classification_search_space(space),
        "controls": {
            **deepcopy(controls),
            "sampling_seed": sampling_seed,
            **(
                {} if llm_feedback_format == "legacy"
                else {"llm_feedback_format": llm_feedback_format}
            ),
            **(
                {} if llm_scheduling == "legacy"
                else {"llm_scheduling": llm_scheduling}
            ),
        },
        "result": deepcopy(result),
        "actual_fit_evaluations": fits,
        "actual_model_calls": calls,
        "llm": None if bounded_client is None else {
            "max_calls": max_llm_calls,
            "max_call_seconds": max_call_seconds,
            "calls": deepcopy(bounded_client.calls),
        },
        "reserved_test_evaluation": "not_performed",
        "promotion_allowed": False,
    }
