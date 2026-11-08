"""Fresh sequential paired cases; plan preparation performs no fits or generation."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path

from backend.ai.candidate_selector import CandidateIDSelector
from backend.evaluation.splitting import split_classification_data
from backend.evolution.candidate_search import run_candidate_selection_search
from backend.evolution.random_candidate_search import run_random_candidate_selection_search
from backend.evolution.candidate_records import (
    capture_candidate_run_context, build_candidate_search_record,
    save_candidate_search_record, load_candidate_search_record,
)
from backend.evolution.search_space import validate_classification_search_space
from backend.memory.assessment_records import memory_record_hash
from backend.ml.fingerprints import fingerprint_classification_data

VERSION = "candidate-pair-plan/1.0"
ARMS = {"llm_guided", "random_selector"}
DEFAULTS = dict(
    max_evaluations=16, max_generations=4,
    search_timeout_seconds=1800, timeout_seconds=60, max_calls=2,
    call_timeout_seconds=300, pool_limit=10, random_seed=42,
    offspring_per_parent=1, crossover_per_pair=0, survivor_count=1,
    validation_fraction=0.2,
)


def _inputs(X, y, options):
    if set(options) != set(DEFAULTS) | {"numeric_columns", "categorical_columns"}:
        raise ValueError("Search options differ from the paired format.")

    for key, minimum in (
        ("max_evaluations", 1), ("max_generations", 1),
        ("offspring_per_parent", 1), ("crossover_per_pair", 0),
        ("survivor_count", 1),
    ):
        if type(options[key]) is not int or options[key] < minimum:
            raise ValueError(f"Invalid {key}.")

    for key in ("search_timeout_seconds", "timeout_seconds"):
        value = options[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value) or value <= 0
        ):
            raise ValueError(f"Invalid {key}.")

    fingerprint_classification_data(X, y)
    if (
        not isinstance(options["numeric_columns"], list)
        or not isinstance(options["categorical_columns"], list)
    ):
        raise ValueError("Feature groups must be lists.")

    columns = options["numeric_columns"] + options["categorical_columns"]
    if (
        any(not isinstance(column, str) for column in columns)
        or len(columns) != len(set(columns))
        or set(columns) != set(X.columns)
    ):
        raise ValueError("Feature groups must cover all columns exactly once.")

    split = split_classification_data(
        X, y, validation_fraction=options["validation_fraction"],
        random_seed=options["random_seed"],
    )
    return {
        "development": fingerprint_classification_data(X, y),
        "train": fingerprint_classification_data(split.X_train, split.y_train),
        "validation": fingerprint_classification_data(
            split.X_validation, split.y_validation
        ),
    }


def build_candidate_pair_plan(
    X, y, space, *, dataset_version_id, provider,
    numeric_columns, categorical_columns, selection_seed=42,
    arm_order=("random_selector", "llm_guided"), **controls
):
    """X/y are development data only; reserved test data must stay outside."""
    if not isinstance(dataset_version_id, str) or not dataset_version_id.strip():
        raise ValueError("A dataset version ID is required.")
    if type(selection_seed) is not int or not 0 <= selection_seed <= 2**32 - 1:
        raise ValueError("selection_seed must be a uint32 integer.")

    order = list(arm_order)
    if len(order) != 2 or set(order) != ARMS:
        raise ValueError("Each arm must appear exactly once.")
    if set(controls) - set(DEFAULTS):
        raise ValueError("Unknown search control.")

    options = {
        **DEFAULTS, **deepcopy(controls),
        "numeric_columns": deepcopy(numeric_columns),
        "categorical_columns": deepcopy(categorical_columns),
    }
    checked = validate_classification_search_space(space)

    class NoGeneration:
        def generate(self, *args, **kwargs):
            raise AssertionError("Plan preparation cannot generate.")

    CandidateIDSelector(
        NoGeneration(), checked, pool_limit=options["pool_limit"],
        random_seed=options["random_seed"], max_calls=options["max_calls"],
        timeout_seconds=options["call_timeout_seconds"],
    )
    evidence = _inputs(X, y, options)
    dataset = {
        "version_id": dataset_version_id,
        "content_sha256": evidence["development"]["sha256"],
        "partitions_sha256": memory_record_hash(evidence),
    }
    protocol = {
        "id": "candidate-selection-paired-pilot/1.0",
        "metric": "validation_macro_f1",
        "data_role": "caller_supplied_development_only",
        "arm_order": order,
        "selection_seed": selection_seed,
    }
    context = capture_candidate_run_context(
        dataset=dataset, protocol=protocol, provider=provider
    )
    plan = {
        "schema_version": VERSION,
        "context": context,
        "fingerprints": evidence,
        "search_space": checked,
        "search_options": options,
        "maximum_fits": 2 * options["max_evaluations"],
        "maximum_provider_calls": options["max_calls"],
    }
    plan["plan_sha256"] = memory_record_hash(plan)
    return plan


def _validate_plan(plan, X, y):
    source = deepcopy(plan)
    digest = source.pop("plan_sha256")
    if source["schema_version"] != VERSION or digest != memory_record_hash(source):
        raise ValueError("Pair plan version/hash mismatch.")

    options = source["search_options"]
    evidence = _inputs(X, y, options)
    if evidence != source["fingerprints"]:
        raise ValueError("Development data or partitions differ from the plan.")

    context = source["context"]
    if (
        context["dataset"]["content_sha256"]
        != evidence["development"]["sha256"]
        or context["dataset"]["partitions_sha256"]
        != memory_record_hash(evidence)
    ):
        raise ValueError("Dataset evidence differs from the plan.")
    if (
        source["maximum_fits"] != 2 * options["max_evaluations"]
        or source["maximum_provider_calls"] != options["max_calls"]
    ):
        raise ValueError("Pair cap totals differ from arm controls.")

    probe = capture_candidate_run_context(
        dataset=context["dataset"], protocol=context["protocol"],
        provider=context["provider"],
    )
    for field in ("environment", "code_provenance"):
        if probe[field] != context[field]:
            raise ValueError(f"Current {field} differs from the plan.")

    code = probe["code_provenance"]
    if (
        code.get("git_metadata_status") != "available"
        or code.get("working_tree_dirty") is not False
    ):
        raise ValueError("Pair execution requires a clean committed implementation.")

    if (
        context["protocol"]["id"] != "candidate-selection-paired-pilot/1.0"
        or context["protocol"]["metric"] != "validation_macro_f1"
        or context["protocol"]["data_role"]
        != "caller_supplied_development_only"
    ):
        raise ValueError("Unsupported pair protocol.")

    order = context["protocol"]["arm_order"]
    seed = context["protocol"]["selection_seed"]
    if (
        len(order) != 2 or set(order) != ARMS
        or type(seed) is not int or not 0 <= seed <= 2**32 - 1
    ):
        raise ValueError("Invalid pair order/selection seed.")

    checked = validate_classification_search_space(source["search_space"])

    class NoGeneration:
        def generate(self, *args, **kwargs):
            raise AssertionError("Preflight cannot generate.")

    CandidateIDSelector(
        NoGeneration(), checked, pool_limit=options["pool_limit"],
        random_seed=options["random_seed"], max_calls=options["max_calls"],
        timeout_seconds=options["call_timeout_seconds"],
    )


def _write_once(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def run_candidate_pair(plan, X, y, *, client, output_root):
    """Explicit live-execution API; offline installation tests mock all fits/calls."""
    plan = deepcopy(plan)
    _validate_plan(plan, X, y)
    if not callable(getattr(client, "generate", None)):
        raise ValueError("Guided arm requires a provider client.")

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    case = root / plan["plan_sha256"]
    case.mkdir()
    _write_once(case / "plan.json", plan)
    records, results = {}, {}

    for arm in plan["context"]["protocol"]["arm_order"]:
        _validate_plan(plan, X, y)
        options = deepcopy(plan["search_options"])
        context = deepcopy(plan["context"])
        context["started_at"] = datetime.now(timezone.utc).isoformat()
        context["protocol"].update(plan_sha256=plan["plan_sha256"], arm=arm)

        if arm == "llm_guided":
            result = run_candidate_selection_search(
                plan["search_space"], X.copy(deep=True), y.copy(deep=True),
                client=client, **options,
            )
        else:
            slots = options.pop("max_calls")
            decision_timeout = options.pop("call_timeout_seconds")
            context["provider"] = {
                "name": "none", "model": "none", "settings": {}
            }
            result = run_random_candidate_selection_search(
                plan["search_space"], X.copy(deep=True), y.copy(deep=True),
                max_selections=slots,
                selection_timeout_seconds=decision_timeout,
                selection_seed=plan["context"]["protocol"]["selection_seed"],
                **options,
            )

        record = build_candidate_search_record(
            result, plan["search_space"], context=context
        )
        save_candidate_search_record(record, case / "records")
        records[arm], results[arm] = record["record_sha256"], result

    scores = {
        arm: (
            result["survivors"][0]["metrics"]["f1_macro"]
            if result["survivors"] else None
        )
        for arm, result in results.items()
    }
    delta = (
        scores["llm_guided"] - scores["random_selector"]
        if all(score is not None for score in scores.values()) else None
    )
    summary = {
        "schema_version": "candidate-pair-summary/1.0",
        "plan_sha256": plan["plan_sha256"],
        "arm_records": records,
        "best_validation_macro_f1": scores,
        "llm_minus_random": delta,
        "actual_fits": sum(r["total_evaluations"] for r in results.values()),
        "actual_provider_calls": sum(r["model_calls"] for r in results.values()),
    }
    if (
        summary["actual_fits"] > plan["maximum_fits"]
        or summary["actual_provider_calls"] > plan["maximum_provider_calls"]
    ):
        raise ValueError("Paired case exceeded its planned caps.")

    summary["summary_sha256"] = memory_record_hash(summary)
    for arm, digest in records.items():
        if load_candidate_search_record(
            case / "records", digest
        )["result"] != results[arm]:
            raise ValueError("Saved arm record failed readback.")

    _write_once(case / "summary.json", summary)
    return summary
