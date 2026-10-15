"""Opt-in research engine; incompatible with frozen v1 records/protocols."""
import copy
import hashlib
import itertools
import json
import math
import random
import time
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC

from backend.ml.data_validation import (
    validate_classification_inputs, validate_feature_columns,
)
from backend.ml.fingerprints import fingerprint_classification_data
from backend.evolution.population_v2_1 import select_population, choose_offspring
from backend.evolution.context_v2 import development_profile, measured_memory, FEEDBACK_POLICY
from backend.evolution.novelty_v2_1 import proposal_novelty, proposal_response_schema
from backend.evolution.guidance_request_v2_1 import request_candidate


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def search_space():
    grids = {
        "logistic_regression": {"C": [.01, .1, 1., 10., 100., 1000.],
                                "class_weight": [None, "balanced"]},
        "random_forest": {"max_depth": [None, 5, 15],
                          "min_samples_leaf": [1, 3], "max_features": ["sqrt", .8]},
        "gradient_boosting": {"learning_rate": [.03, .1, .3],
                              "max_depth": [1, 3], "n_estimators": [50, 100]},
        "svm": {"C": [.1, 1., 10.], "gamma": ["scale", "auto"],
                "class_weight": [None, "balanced"]},
        "knn": {"n_neighbors": [3, 7, 15], "weights": ["uniform", "distance"],
                "p": [1, 2]},
    }
    result = []
    for model, grid in grids.items():
        for values in itertools.product(*grid.values()):
            for imputer, scaler, features in itertools.product(
                ["mean", "median"], ["none", "standard", "robust"], ["all", "top50"]
            ):
                result.append(dict(model=model, parameters=dict(zip(grid, values)),
                                   imputer=imputer, scaler=scaler, features=features))
    return result


def build(spec, numeric, categorical, seed):
    if encode(spec) not in {encode(s) for s in search_space()}:
        raise ValueError("Configuration outside the v2 space")
    transforms = []
    if numeric:
        steps = [("imputer", SimpleImputer(strategy=spec["imputer"]))]
        if spec["scaler"] != "none":
            scaler = StandardScaler() if spec["scaler"] == "standard" else RobustScaler()
            steps.append(("scaler", scaler))
        transforms.append(("numeric", Pipeline(steps), numeric))
    if categorical:
        transforms.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    constructors = {
        "logistic_regression": lambda p: LogisticRegression(max_iter=5000, **p),
        "random_forest": lambda p: RandomForestClassifier(n_estimators=100,
                                                         random_state=seed, n_jobs=1, **p),
        "gradient_boosting": lambda p: GradientBoostingClassifier(random_state=seed, **p),
        "svm": lambda p: SVC(**p),
        "knn": lambda p: KNeighborsClassifier(n_jobs=1, **p),
    }
    steps = [("preprocessing", ColumnTransformer(transforms, sparse_threshold=0))]
    if spec["features"] == "top50":
        steps.append(("features", SelectPercentile(f_classif, percentile=50)))
    steps.append(("classifier", constructors[spec["model"]](spec["parameters"])))
    return Pipeline(steps)


def proposal_schema(grid):
    branches = []
    for family in sorted({s["model"] for s in grid}):
        parameters = {encode(s["parameters"]): s["parameters"]
                      for s in grid if s["model"] == family}
        properties = dict(model={"const": family}, parameters={"enum": list(parameters.values())},
                          imputer={"enum": ["mean", "median"]},
                          scaler={"enum": ["none", "standard", "robust"]},
                          features={"enum": ["all", "top50"]})
        branches.append(dict(type="object", properties=properties,
                             required=list(properties), additionalProperties=False))
    return {"oneOf": branches}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def decode_response(text):
    if not isinstance(text, str) or len(text.encode()) > 8192:
        raise ValueError("Response size/type")
    return json.loads(text, object_pairs_hook=_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def run(X, y, *, numeric_columns, categorical_columns, mode="evolution",
        client=None, seed=42, folds=3, max_fits=60, max_calls=2,
        pool_limit=10, provider_timeout=300, measured_feedback=True,
        fit_timeout_seconds=None, deadline_at=None,
        population_size=10, tournament_size=3, max_request_bytes=24000):
    """Use development data ONLY. No final-test evaluation or final refit."""
    if type(measured_feedback) is not bool:
        raise ValueError("measured_feedback must be boolean")
    for name, value in (("fit_timeout_seconds", fit_timeout_seconds), ("deadline_at", deadline_at)):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError("Invalid " + name)
    expired = lambda: deadline_at is not None and time.monotonic() >= deadline_at
    for value, minimum in ((seed, 0), (folds, 2), (max_fits, 1),
                           (max_calls, 0), (pool_limit, 1),
                           (population_size, 5), (tournament_size, 1), (max_request_bytes, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError("Invalid integer control")
    if max_request_bytes > 1048576:
        raise ValueError("Request byte limit exceeds the supported maximum")
    if not tournament_size <= population_size <= 720:
        raise ValueError("Invalid population or tournament size")
    if seed > 2**32-1 or max_fits < 5*folds or pool_limit > 50:
        raise ValueError("Invalid seed, pool limit, or insufficient warm-start budget")
    if (type(provider_timeout) not in (int, float)
            or not math.isfinite(provider_timeout) or provider_timeout <= 0):
        raise ValueError("Invalid provider timeout")
    if mode not in {"evolution", "random", "pool", "proposal"}:
        raise ValueError("Unknown mode")
    if mode in {"pool", "proposal"} and not callable(getattr(client, "generate", None)):
        raise ValueError("LLM client required")
    errors = validate_classification_inputs(X, y) + validate_feature_columns(
        X, numeric_columns=numeric_columns, categorical_columns=categorical_columns)
    if errors or y.value_counts().min() < folds:
        raise ValueError("Invalid data/columns or too few examples per class")
    X, y = X.copy(deep=True), y.copy(deep=True)
    for name in numeric_columns:
        X[name] = X[name].astype(float)
    for name in categorical_columns:
        X[name] = X[name].astype(object).where(X[name].notna(), np.nan)
    dataset = fingerprint_classification_data(X, y)
    context = development_profile(X, y, numeric_columns=numeric_columns,
                                  categorical_columns=categorical_columns)
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y))
    rng, grid = random.Random(seed), search_space()
    evo_rng = random.Random(int(digest({"seed": seed, "stream": "evolution"}), 16))
    pool_rng = random.Random(int(digest({"seed": seed, "stream": "pool"}), 16))
    selection_rng = random.Random(int(digest({"seed": seed, "stream": "selection"}), 16))
    known, records, decisions = set(), [], []
    fits = calls = attempts = opportunities = 0

    def evaluate(spec, origin, parent_ids=()):
        nonlocal fits
        fits_before = fits
        ident, scores, failures, converged = digest(spec), [], [], True
        known.add(ident)  # includes failures, so they cannot be retried
        # Keep selected-candidate evidence even when no fold can start.
        template = None if expired() else build(spec, numeric_columns, categorical_columns, seed)
        for train, valid in splits:
            if expired():
                failures.append("SearchDeadline")
                break
            fits += 1  # count an attempted fit even if it fails
            try:
                if fit_timeout_seconds is not None:
                    from backend.evaluation.fold_worker_v2 import evaluate_fold
                    timeout = fit_timeout_seconds
                    if deadline_at is not None:
                        timeout = min(timeout, max(.000001, deadline_at - time.monotonic()))
                    outcome = evaluate_fold(template, X.iloc[train], y.iloc[train],
                                            X.iloc[valid], y.iloc[valid], timeout_seconds=timeout)
                    if outcome["status"] == "completed":
                        scores.append(outcome["score"])
                        converged &= outcome["converged"]
                    else:
                        failures.append(outcome["error_type"])
                    continue
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fitted = clone(template).fit(X.iloc[train], y.iloc[train])
                    scores.append(float(f1_score(y.iloc[valid], fitted.predict(X.iloc[valid]),
                                                 average="macro", zero_division=0)))
                converged &= not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            except Exception as error:
                failures.append(type(error).__name__)
        eligible = not failures and converged and len(scores) == folds
        ancestors = {r["candidate_id"]: r["generation"] for r in records}
        generation = 1 + max(ancestors[p] for p in parent_ids) if parent_ids else 0
        records.append(dict(candidate_id=ident, pipeline=copy.deepcopy(spec), origin=origin,
                            parent_ids=list(parent_ids), generation=generation,
                            fold_attempts=fits-fits_before,
                            search_attempt=None if origin == "warm_start" else attempts-1,
                            fold_scores=scores, errors=failures, converged=converged,
                            mean_f1=float(np.mean(scores)) if eligible else None,
                            fold_std=float(np.std(scores, ddof=1)) if eligible else None))

    # One configuration per family, with identical warm starts across all arms.
    for family in sorted({s["model"] for s in grid}):
        if expired():
            break
        evaluate(rng.choice([s for s in grid if s["model"] == family]), "warm_start")
    while not expired() and fits + folds <= max_fits and len(known) < len(grid):
        unseen = [s for s in grid if digest(s) not in known]
        population = select_population(records, grid, size=population_size)
        offspring = choose_offspring(population, grid, known, evo_rng, tournament_size=tournament_size)
        chosen, origin = offspring["pipeline"], offspring["operator"]
        parent_ids = offspring["parent_ids"]
        if attempts % 2 == 0 and mode != "evolution" and opportunities < max_calls:
            pool = pool_rng.sample(unseen, min(pool_limit, len(unseen)))
            if mode == "random":
                opportunities += 1
                chosen, origin = selection_rng.choice(pool), "random_selection"
                parent_ids = []
            else:
                feedback = measured_memory(records, grid) if measured_feedback else []
                payload = dict(protocol="discovery-v2.1", feedback=feedback,
                               instruction="Choose an unseen configuration to improve measured macro F1.",
                               dataset_summary=copy.deepcopy(context),
                               feedback_policy=FEEDBACK_POLICY)
                if mode == "pool":
                    options = {digest(s): s for s in pool}
                    payload["candidates"] = options
                    schema = {"type": "object", "properties": {"candidate_id": {
                        "type": "string", "enum": list(options)}},
                        "required": ["candidate_id"], "additionalProperties": False}
                else:
                    options = {digest(s): s for s in unseen}
                    schema = proposal_response_schema(grid, known)
                    payload["allowed_space"] = proposal_schema(grid)
                    payload["excluded_ids"] = sorted(known)
                    payload.update(proposal_novelty(grid, known))
                if expired():
                    break
                call_timeout = provider_timeout
                if deadline_at is not None:
                    call_timeout = min(call_timeout, max(.000001, deadline_at - time.monotonic()))
                opportunities += 1
                proposed, decision = request_candidate(client, payload, schema, options, known, grid,
                    mode=mode, timeout_seconds=call_timeout, max_request_bytes=max_request_bytes,
                    deadline_at=deadline_at)
                calls += int(decision["provider_called"])
                decision["attempt"] = attempts
                decision["opportunity_index"] = opportunities - 1
                if proposed is not None:
                    chosen, origin, parent_ids = proposed, "llm_" + mode, []
                decisions.append(decision)  # skipped requests consume no provider-call budget
        attempts += 1
        evaluate(chosen, origin, parent_ids)
    eligible = [r for r in records if r["mean_f1"] is not None]
    result = dict(protocol="discovery-v2.1", mode=mode, seed=seed, folds=folds,
                  measured_feedback=measured_feedback, max_request_bytes=max_request_bytes,
                  pool_limit=pool_limit, provider_timeout=provider_timeout,
                  dataset_summary=copy.deepcopy(context), feedback_policy=FEEDBACK_POLICY,
                  fit_timeout_seconds=fit_timeout_seconds,
                  population_size=population_size, tournament_size=tournament_size,
                  population_ids=[r["candidate_id"] for r in select_population(records, grid, size=population_size)],
                  evolution_policy="steady_state_family_elites_tournament_crossover_or_mutation_sorted_parameters_v2",
                  random_streams=["warm_start", "evolution", "pool", "selection"],
                  stop_reason="deadline_exhausted" if expired() else (
                      "space_exhausted" if len(known) == len(grid) else "fit_budget_exhausted"),
                  dataset=dataset,
                  space_sha256=digest(grid), fold_sha256=digest([
                      [a.tolist(), b.tolist()] for a, b in splits]),
                  max_fits=max_fits, actual_fits=fits, max_calls=max_calls,
                  actual_calls=calls, selection_opportunities=opportunities,
                  records=records, decisions=decisions,
                  best=max(eligible, key=lambda r: (r["mean_f1"], r["candidate_id"])) if eligible else None,
                  limitations=["Development CV only; no independent test result.",
                               "Durable reservations require the bounded execution wrapper.",
                               "Byte limits do not guarantee a model token-context fit."])
    result["result_sha256"] = digest(result)
    return result
