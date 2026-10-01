import json
from copy import deepcopy
from itertools import product
from random import Random

from backend.ml.validation import validate_pipeline


def generate_crossover(
    parent_a: dict,
    parent_b: dict,
    *,
    count: int,
    random_seed: int = 42,
) -> list[dict]:
    """Return up to count distinct children combining two parents."""
    for parent in (parent_a, parent_b):
        if validate_pipeline(parent):
            raise ValueError("Invalid parent pipeline.")
        json.dumps(parent, allow_nan=False)

    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError("random_seed must be an integer.")

    paths = [
        ("preprocessing", "numeric", "scaler"),
        ("model", "hyperparameters", "C"),
        ("model", "hyperparameters", "max_iter"),
        ("model", "hyperparameters", "class_weight"),
    ]

    def key(pipeline):
        return json.dumps(pipeline, sort_keys=True, allow_nan=False)

    seen = {key(parent_a), key(parent_b)}
    children = []

    for choices in product((0, 1), repeat=len(paths)):
        child = deepcopy(parent_a)
        for choice, (section, group, setting) in zip(choices, paths):
            source = parent_a if choice == 0 else parent_b
            child[section][group][setting] = source[section][group][setting]

        child_key = key(child)
        if child_key in seen:
            continue
        if validate_pipeline(child):
            raise ValueError("Crossover produced an invalid pipeline.")
        seen.add(child_key)
        children.append(child)

    Random(random_seed).shuffle(children)
    return children[:count]
