"""Measured steady-state population and operators within the declared grid."""
import copy
import hashlib
import json
import math


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _id(value):
    return hashlib.sha256(_encode(value).encode()).hexdigest()


def _checked(records, grid):
    members = {_encode(spec) for spec in grid}
    seen = set()
    eligible = []
    for record in records:
        spec, ident = record["pipeline"], record["candidate_id"]
        if _encode(spec) not in members or ident != _id(spec) or ident in seen:
            raise ValueError("Invalid or repeated population record")
        seen.add(ident)
        score = record["mean_f1"]
        if score is None:
            continue
        if (type(score) not in (int, float) or not math.isfinite(score) or
                not 0 <= score <= 1 or record["errors"] or record["converged"] is not True):
            raise ValueError("Invalid measured population fitness")
        eligible.append(record)
    return sorted(eligible, key=lambda r: (r["mean_f1"], r["candidate_id"]), reverse=True)


def select_population(records, grid, *, size=10):
    families = {spec["model"] for spec in grid}
    if type(size) is not int or not len(families) <= size <= len(grid):
        raise ValueError("Invalid population size")
    ranked = _checked(records, grid)
    keep, represented = [], set()
    # Protect the best eligible individual of each represented family.
    for record in ranked:
        family = record["pipeline"]["model"]
        if family not in represented:
            keep.append(record)
            represented.add(family)
    selected = {record["candidate_id"] for record in keep}
    for record in ranked:
        if len(keep) >= size:
            break
        if record["candidate_id"] not in selected:
            keep.append(record)
            selected.add(record["candidate_id"])
    keep.sort(key=lambda r: (r["mean_f1"], r["candidate_id"]), reverse=True)
    return copy.deepcopy(keep)


def _tournament(population, rng, size):
    sampled = rng.sample(population, min(size, len(population)))
    return max(sampled, key=lambda r: (r["mean_f1"], r["candidate_id"]))


def _cross(first, second, rng):
    a, b = first["pipeline"], second["pipeline"]
    child = copy.deepcopy(rng.choice((a, b)))
    for gene in ("imputer", "scaler", "features"):
        child[gene] = rng.choice((a[gene], b[gene]))
    if a["model"] == b["model"]:
        for gene in sorted(child["parameters"]):
            child["parameters"][gene] = rng.choice((a["parameters"][gene], b["parameters"][gene]))
    # Across families the model and its entire parameter block stay together.
    return child


def choose_offspring(population, grid, known, rng, *, tournament_size=3):
    if type(tournament_size) is not int or tournament_size < 1:
        raise ValueError("Invalid tournament size")
    population = _checked(population, grid)
    known = set(known)
    by_id = {_id(spec): spec for spec in grid}
    if not known <= set(by_id) or any(r["candidate_id"] not in known for r in population):
        raise ValueError("Population parents must already be evaluated")
    unseen = [spec for ident, spec in by_id.items() if ident not in known]
    if not unseen:
        return None
    if population:
        first = _tournament(population, rng, tournament_size)
        others = [r for r in population if r["candidate_id"] != first["candidate_id"]]
        if others and rng.random() < .5:
            for _ in range(8):
                second = _tournament(others, rng, tournament_size)
                child = _cross(first, second, rng)
                ident = _id(child)
                if ident in by_id and ident not in known:
                    return dict(pipeline=copy.deepcopy(by_id[ident]), operator="crossover",
                                parent_ids=[first["candidate_id"], second["candidate_id"]])
        base = first["pipeline"]
        neighbors = [spec for spec in unseen if spec["model"] == base["model"] and
                     sum(spec[k] != base[k] for k in ("imputer", "scaler", "features")) +
                     sum(spec["parameters"][k] != v for k, v in base["parameters"].items()) == 1]
        if neighbors:
            return dict(pipeline=copy.deepcopy(rng.choice(neighbors)), operator="mutation",
                        parent_ids=[first["candidate_id"]])
    return dict(pipeline=copy.deepcopy(rng.choice(unseen)), operator="exploration", parent_ids=[])
