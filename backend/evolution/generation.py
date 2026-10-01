import json
from copy import deepcopy

from itertools import combinations

from backend.evolution.crossover import generate_crossover
from backend.evolution.mutation import generate_offspring


def build_next_population(
    parents: list[dict],
    *,
    offspring_per_parent: int,
    crossover_per_pair: int = 0,
    random_seed: int = 42,
) -> list[dict]:
    """Keep parents and add distinct mutation and crossover children."""
    if (
        isinstance(crossover_per_pair, bool)
        or not isinstance(crossover_per_pair, int)
        or crossover_per_pair < 0
    ):
        raise ValueError("crossover_per_pair must be a non-negative integer.")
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

    if crossover_per_pair:
        for index, (parent_a, parent_b) in enumerate(combinations(parents, 2)):
            children = generate_crossover(
                parent_a,
                parent_b,
                count=crossover_per_pair,
                random_seed=random_seed + index,
            )
            for child in children:
                key = json.dumps(child, sort_keys=True, allow_nan=False)
                if key in seen:
                    continue
                seen.add(key)
                population.append(deepcopy(child))

    return population
