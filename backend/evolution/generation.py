import json
from copy import deepcopy

from backend.evolution.mutation import generate_offspring


def build_next_population(
    parents: list[dict],
    *,
    offspring_per_parent: int,
    random_seed: int = 42,
) -> list[dict]:
    """Keep parents and add distinct mutations from each parent."""
    if not parents:
        raise ValueError("At least one parent pipeline is required.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError("random_seed must be an integer.")

    population = []
    seen = set()
    for index, parent in enumerate(parents):
        children = generate_offspring(
            parent,
            count=offspring_per_parent,
            random_seed=random_seed + index,
        )
        for pipeline in [parent, *children]:
            key = json.dumps(pipeline, sort_keys=True, allow_nan=False)
            if key in seen:
                continue
            seen.add(key)
            population.append(deepcopy(pipeline))

    return population
