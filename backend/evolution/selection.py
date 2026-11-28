from backend.ml.selection_metrics import resolve_metric
from copy import deepcopy


def select_survivors(
    population_result: dict,
    *,
    count: int,
    selection_metric: str = "f1_macro",
) -> list[dict]:
    """Select up to count converged candidates by the selected validation metric."""
    selection_metric = resolve_metric("classification", selection_metric)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer.")

    eligible = [
        entry
        for entry in population_result["ranked"]
        if entry["converged"] is True
    ]
    if not eligible:
        raise ValueError("No converged candidates are available.")

    eligible.sort(
        key=lambda entry: entry["metrics"][selection_metric],
        reverse=True,
    )
    return deepcopy(eligible[:count])
