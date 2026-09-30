from copy import deepcopy


def select_survivors(
    population_result: dict,
    *,
    count: int,
) -> list[dict]:
    """Select up to count converged candidates by validation macro F1."""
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
        key=lambda entry: entry["metrics"]["f1_macro"],
        reverse=True,
    )
    return deepcopy(eligible[:count])
