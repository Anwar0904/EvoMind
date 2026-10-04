from copy import deepcopy
from itertools import combinations

from backend.evolution.crossover import generate_crossover
from backend.evolution.lineage import build_lineage_event, pipeline_id
from backend.evolution.mutation import generate_offspring


def build_next_population_with_lineage(
    parents: list[dict],
    *,
    offspring_per_parent: int,
    crossover_per_pair: int = 0,
    random_seed: int = 42,
    search_space: dict | None = None,
) -> dict:
    """Keep parents and produce children with their actual lineage events."""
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
    lineage = []

    def record(child, *, operator, sources, indices, seed=None):
        key = pipeline_id(child)
        status = "skipped_duplicate" if key in seen else "included"
        lineage.append(build_lineage_event(
            operator=operator,
            parents=sources,
            child=child,
            parent_indices=indices,
            status=status,
            random_seed=seed,
        ))
        if key not in seen:
            seen.add(key)
            population.append(deepcopy(child))

    if search_space is not None:
        from backend.evolution.search_space import validate_classification_search_space

        search_space = validate_classification_search_space(search_space)
        allowed = {pipeline_id(item) for item in search_space["candidates"]}
        if any(pipeline_id(parent) not in allowed for parent in parents):
            raise ValueError("Parent is outside the declared search space.")
        for index, parent in enumerate(parents):
            record(
                parent, operator="retained",
                sources=[parent], indices=[index],
            )

    for index, parent in enumerate(parents):
        seed = random_seed + index
        children = generate_offspring(
            parent,
            count=offspring_per_parent,
            random_seed=seed,
            **({} if search_space is None else {"search_space": search_space}),
        )
        if search_space is None:
            record(
                parent,
                operator="retained",
                sources=[parent],
                indices=[index],
            )
        for child in children:
            record(
                child,
                operator="mutation",
                sources=[parent],
                indices=[index],
                seed=seed,
            )

    if crossover_per_pair:
        pairs = combinations(enumerate(parents), 2)
        for index, ((index_a, parent_a), (index_b, parent_b)) in enumerate(pairs):
            seed = random_seed + index
            children = generate_crossover(
                parent_a,
                parent_b,
                count=crossover_per_pair,
                random_seed=seed,
            )
            for child in children:
                record(
                    child,
                    operator="crossover",
                    sources=[parent_a, parent_b],
                    indices=[index_a, index_b],
                    seed=seed,
                )

    return {"population": population, "lineage": lineage}


def build_next_population(
    parents: list[dict],
    *,
    offspring_per_parent: int,
    crossover_per_pair: int = 0,
    random_seed: int = 42,
    lineage: list[dict] | None = None,
    search_space: dict | None = None,
) -> list[dict]:
    """Return a population and optionally collect its production events."""
    if lineage is not None and not isinstance(lineage, list):
        raise ValueError("lineage must be a list or None.")
    report = build_next_population_with_lineage(
        parents,
        offspring_per_parent=offspring_per_parent,
        crossover_per_pair=crossover_per_pair,
        random_seed=random_seed,
        **({} if search_space is None else {"search_space": search_space}),
    )
    if lineage is not None:
        lineage.extend(deepcopy(report["lineage"]))
    return report["population"]
