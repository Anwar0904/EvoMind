"""Validate completed v2 results without fits or provider calls."""
import copy
import hashlib
import inspect
import math
import random

import numpy as np
from sklearn.model_selection import StratifiedKFold

from backend.evolution import discovery_v2_1 as d
from backend.evolution.context_v2 import development_profile, measured_memory, FEEDBACK_POLICY
from backend.evolution.novelty_v2_1 import proposal_novelty
from backend.evolution.population_v2_1 import select_population, choose_offspring
from backend.ml.fingerprints import fingerprint_classification_data


REJECTION_REASONS = {
    "provider_error", "response_type", "response_encoding", "response_too_large",
    "duplicate_json_keys", "nonfinite_json", "invalid_json", "response_shape",
    "candidate_id_type", "repeated_configuration", "candidate_not_in_pool",
    "nonfinite_or_invalid_configuration", "outside_search_space",
    "configuration_not_available", "noncanonical_configuration", "local_validation_error",
}


def _require(condition, label):
    if not condition:
        raise ValueError("Invalid v2.1 result: " + label)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _equal(left, right):
    return d.encode(left) == d.encode(right)


def validate_result(result, X, y, *, variant, controls):
    """Bind a result to supplied development data/controls; reject inconsistencies.

    This checks internal evidence, not proof that a provider or fit really ran.
    Caller owns the frozen protocol, provenance and independent test partition.
    """
    from backend.evaluation.research_variants_v2_1 import VARIANTS
    try:
        _validate(result, X, y, variant, controls, VARIANTS)
    except (KeyError, TypeError, IndexError, OverflowError, RecursionError) as error:
        raise ValueError("Malformed v2.1 result") from error
    return True


def _validate(r, X, y, variant, controls, variants):
    _require(isinstance(r, dict) and variant in variants, "shape/variant")
    _require(d.digest({k: v for k, v in r.items() if k != "result_sha256"}) == r.get("result_sha256"), "hash")
    parameters = inspect.signature(d.run).parameters
    allowed = set(parameters) - {"X", "y", "mode", "client", "measured_feedback", "deadline_at"}
    _require(not set(controls)-allowed-{"deadline_at"}, "unknown controls")
    options = {name: copy.deepcopy(controls.get(name, parameters[name].default)) for name in allowed}
    mode, feedback = variants[variant]
    guided = mode in {"pool", "proposal"}
    _require(r["protocol"] == "discovery-v2.1" and r["research_variant"] == variant and
             r["mode"] == mode and r["measured_feedback"] is feedback, "fixed variant")
    for name in ("seed", "folds", "max_fits", "max_calls", "max_request_bytes", "pool_limit",
                 "provider_timeout", "fit_timeout_seconds", "population_size", "tournament_size"):
        _require(_equal(r[name], options[name]), "control " + name)
    _require(r["feedback_policy"] == FEEDBACK_POLICY, "feedback policy")
    _require(r["allowed_llm_roles"] == (["pipeline_guidance"] if guided else []), "role isolation")
    _require(r["evolution_policy"] == "steady_state_family_elites_tournament_crossover_or_mutation_sorted_parameters_v2" and
             r["random_streams"] == ["warm_start", "evolution", "pool", "selection"], "search policies")
    X, y = X.copy(deep=True), y.copy(deep=True)
    for name in options["numeric_columns"]:
        X[name] = X[name].astype(float)
    for name in options["categorical_columns"]:
        X[name] = X[name].astype(object).where(X[name].notna(), np.nan)
    _require(_equal(r["dataset"], fingerprint_classification_data(X, y)), "development data")
    profile = development_profile(X, y, numeric_columns=options["numeric_columns"],
                                  categorical_columns=options["categorical_columns"])
    _require(_equal(r["dataset_summary"], profile), "development profile")
    folds, seed = r["folds"], r["seed"]
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y))
    _require(r["fold_sha256"] == d.digest([[a.tolist(), b.tolist()] for a, b in splits]), "fold partition")
    grid = d.search_space()
    members = {d.digest(s): s for s in grid}
    _require(r["space_sha256"] == d.digest(grid), "space")
    records, decisions, audit = r["records"], r["decisions"], r["llm_call_audit"]
    _require(all(isinstance(v, list) for v in (records, decisions, audit)), "record lists")
    _require(_integer(r["actual_fits"]) and r["actual_fits"] <= r["max_fits"], "fit cap")
    _require(_integer(r["actual_calls"]) and r["actual_calls"] <= (r["max_calls"] if guided else 0), "call cap")
    _require(
        _integer(r["selection_opportunities"])
        and r["selection_opportunities"] <= r["max_calls"],
        "opportunity cap",
    )
    if mode == "evolution":
        _require(
            r["selection_opportunities"] == 0,
            "no evolution intervention",
        )
    stop = r["stop_reason"]
    _require(stop in {"deadline_exhausted", "fit_budget_exhausted", "space_exhausted"}, "stop reason")
    known, prior, fit_count = set(), [], 0
    for index, record in enumerate(records):
        _require(set(record) == {"candidate_id", "pipeline", "origin", "parent_ids", "generation",
                 "fold_attempts", "search_attempt", "fold_scores", "errors", "converged", "mean_f1", "fold_std"}, "record fields")
        ident = record["candidate_id"]
        _require(ident in members and ident not in known and _equal(record["pipeline"], members[ident]), "identity/novelty")
        scores, errors, attempted = record["fold_scores"], record["errors"], record["fold_attempts"]
        _require(isinstance(scores, list) and all(_number(v) and 0 <= v <= 1 for v in scores), "fold scores")
        _require(isinstance(errors, list) and all(isinstance(v, str) and v and len(v) <= 128 for v in errors), "errors")
        _require(type(record["converged"]) is bool and _integer(attempted) and attempted <= folds, "fold accounting")
        deadline_marker = len(scores)+len(errors) == attempted+1 and errors[-1:] == ["SearchDeadline"]
        _require(len(scores)+len(errors) == attempted or deadline_marker, "attempted folds")
        if attempted < folds or deadline_marker:
            _require(stop == "deadline_exhausted" and index == len(records)-1, "partial record")
        eligible = attempted == folds and len(scores) == folds and not errors and record["converged"]
        if eligible:
            _require(_number(record["mean_f1"]) and math.isclose(record["mean_f1"], float(np.mean(scores)), rel_tol=0, abs_tol=1e-12), "mean score")
            _require(_number(record["fold_std"]) and math.isclose(record["fold_std"], float(np.std(scores, ddof=1)), rel_tol=0, abs_tol=1e-12), "fold standard deviation")
        else:
            _require(record["mean_f1"] is None and record["fold_std"] is None, "ineligible score")
        parents = record["parent_ids"]
        ancestors = {p["candidate_id"]: p for p in prior}
        _require(isinstance(parents, list) and len(set(parents)) == len(parents) and all(p in ancestors and ancestors[p]["mean_f1"] is not None for p in parents), "eligible prior parents")
        generation = 1+max(ancestors[p]["generation"] for p in parents) if parents else 0
        _require(_integer(record["generation"]) and record["generation"] == generation, "generation")
        known.add(ident)
        prior.append(record)
        fit_count += attempted
    _require(fit_count == r["actual_fits"], "total fits")
    eligible = [p for p in records if p["mean_f1"] is not None]
    best = max(eligible, key=lambda p: (p["mean_f1"], p["candidate_id"])) if eligible else None
    _require(_equal(r["best"], best), "winner")
    _require(r["population_ids"] == [p["candidate_id"] for p in select_population(records, grid, size=r["population_size"])], "final population")
    if stop == "space_exhausted":
        _require(len(known) == len(grid), "space exhaustion")
    if stop == "fit_budget_exhausted":
        _require(fit_count+folds > r["max_fits"] and len(records) >= 5, "budget exhaustion")
    _require(not decisions or guided, "non-LLM decisions")
    _require(sum(v.get("provider_called") is True for v in decisions) == r["actual_calls"] == len(audit), "call totals")
    warm_rng = random.Random(seed)
    evo_rng = random.Random(int(d.digest({"seed": seed, "stream": "evolution"}), 16))
    pool_rng = random.Random(int(d.digest({"seed": seed, "stream": "pool"}), 16))
    selection_rng = random.Random(int(d.digest({"seed": seed, "stream": "selection"}), 16))
    families = sorted({s["model"] for s in grid})
    for index, record in enumerate(records[:5]):
        expected = warm_rng.choice([s for s in grid if s["model"] == families[index]])
        _require(_equal(record["pipeline"], expected) and record["origin"] == "warm_start" and
                 record["parent_ids"] == [] and record["search_attempt"] is None, "warm start")
    if len(records) < 5:
        _require(stop == "deadline_exhausted" and not decisions, "incomplete warm starts")
    by_attempt = {}
    for decision in decisions:
        _require(not set(decision)-{"attempt", "prompt_sha256", "request_sha256", "request_bytes",
                 "max_request_bytes", "response_bytes", "response_sha256", "provider_called",
                 "status", "reason", "candidate_id", "error_type", "opportunity_index", "rejected_candidate_id"}, "decision fields")
        attempt = decision["attempt"]
        _require(_integer(attempt) and attempt % 2 == 0 and attempt not in by_attempt, "decision scheduling")
        _require(not by_attempt or attempt > max(by_attempt), "decision order")
        by_attempt[attempt] = decision
    consumed_calls = audit_index = consumed_opportunities = 0
    # Replay deterministic warm starts, evolution, pools and random interventions.
    for attempt in range(len(records[5:]) + (1 if by_attempt.get(len(records[5:])) else 0)):
        prefix = records[:5+attempt]
        known = {p["candidate_id"] for p in prefix}
        unseen = [s for s in grid if d.digest(s) not in known]
        population = select_population(prefix, grid, size=r["population_size"])
        offspring = choose_offspring(population, grid, known, evo_rng, tournament_size=r["tournament_size"])
        _require(offspring is not None, "offspring after exhaustion")
        chosen, origin, parents = offspring["pipeline"], offspring["operator"], offspring["parent_ids"]
        decision = by_attempt.pop(attempt, None)
        if (attempt % 2 == 0 and mode != "evolution"
                and consumed_opportunities < r["max_calls"]):
            pool = pool_rng.sample(unseen, min(r["pool_limit"], len(unseen)))
            if mode == "random":
                consumed_opportunities += 1
                chosen, origin, parents = selection_rng.choice(pool), "random_selection", []
            elif guided:
                _require(
                    decision is not None
                    and decision.get("opportunity_index") == consumed_opportunities,
                    "opportunity identity",
                )
                consumed_opportunities += 1
                options = {d.digest(s): s for s in (pool if mode == "pool" else unseen)}
                schema = ({"type": "object", "properties": {"candidate_id": {"type": "string", "enum": list(options)}},
                           "required": ["candidate_id"], "additionalProperties": False} if mode == "pool" else d.proposal_response_schema(grid, known))
                payload = dict(protocol="discovery-v2.1", feedback=measured_memory(prefix, grid) if feedback else [],
                    instruction="Choose an unseen configuration to improve measured macro F1.",
                    dataset_summary=profile, feedback_policy=FEEDBACK_POLICY)
                if mode == "pool":
                    payload["candidates"] = options
                else:
                    payload.update(allowed_space=d.proposal_schema(grid), excluded_ids=sorted(known))
                    payload.update(proposal_novelty(grid, known))
                request = d.encode({"prompt": d.encode(payload), "schema": schema}).encode()
                _require(decision["prompt_sha256"] == d.digest(payload) and decision["request_sha256"] == hashlib.sha256(request).hexdigest() and
                         decision["request_bytes"] == len(request) and type(decision["request_bytes"]) is int and
                         _equal(decision["max_request_bytes"], r["max_request_bytes"]), "request evidence")
                called, status, reason = decision["provider_called"], decision["status"], decision["reason"]
                _require(type(called) is bool, "dispatch flag")
                if not called:
                    _require(status == "skipped" and reason in {"request_too_large", "search_deadline"}, "skip")
                    _require((reason == "request_too_large") == (len(request) > r["max_request_bytes"]), "size skip")
                    if reason == "search_deadline":
                        _require(stop == "deadline_exhausted", "deadline skip")
                    _require(decision["response_bytes"] is None and decision["response_sha256"] is None, "skip response")
                else:
                    _require(len(request) <= r["max_request_bytes"] and status in {"accepted", "rejected"}, "dispatched status")
                    entry = audit[audit_index]
                    _require(not set(entry)-{"role", "call_number", "prompt_sha256", "status",
                             "elapsed_seconds", "error_type"}, "audit fields")
                    _require(entry["role"] == "pipeline_guidance" and type(entry["call_number"]) is int and entry["call_number"] == audit_index+1 and
                             entry["prompt_sha256"] == decision["prompt_sha256"] and _number(entry["elapsed_seconds"]) and entry["elapsed_seconds"] >= 0, "call audit")
                    _require(entry["status"] == ("provider_error" if reason == "provider_error" else "returned"), "provider outcome")
                    if reason == "provider_error":
                        _require(entry["error_type"] == decision["error_type"], "provider error")
                    size, sha = decision["response_bytes"], decision["response_sha256"]
                    _require((size is None and sha is None) or (_integer(size) and _hash(sha)), "response evidence")
                    if reason in {"provider_error", "response_type", "response_encoding"}:
                        _require(size is None, "unavailable response")
                    else:
                        _require(size is not None and (size > 8192 if reason == "response_too_large" else size <= 8192), "response size")
                    if status == "accepted":
                        _require(reason == "valid_unseen_configuration" and decision["candidate_id"] in options, "accepted candidate")
                        chosen, origin, parents = options[decision["candidate_id"]], "llm_"+mode, []
                    else:
                        _require(reason in REJECTION_REASONS and isinstance(decision["error_type"], str), "rejection reason")
                    consumed_calls += 1
                    audit_index += 1
                if reason == "repeated_configuration":
                    rejected_id = decision.get("rejected_candidate_id")
                    _require(called and status == "rejected" and
                             _hash(rejected_id) and rejected_id in known,
                             "duplicate must reference a previously evaluated candidate")
                else:
                    _require("rejected_candidate_id" not in decision,
                             "unexpected duplicate evidence")
                if status != "accepted":
                    _require("candidate_id" not in decision, "false selection")
            else:
                _require(decision is None, "decision beyond call cap")
        else:
            _require(decision is None, "unscheduled decision")
        if attempt < len(records[5:]):
            record = records[5+attempt]
            _require(type(record["search_attempt"]) is int and record["search_attempt"] == attempt and
                     _equal(record["pipeline"], chosen) and record["origin"] == origin and record["parent_ids"] == parents, "replayed search/lineage")
        else:
            _require(stop == "deadline_exhausted", "decision without fit")
    _require(
        not by_attempt
        and consumed_calls == r["actual_calls"]
        and consumed_opportunities == r["selection_opportunities"],
        "unlinked decisions/opportunities",
    )
