"""Exclusive study slots and a process deadline for an entire v2 search arm."""
import copy
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

from backend.evaluation.research_variants_v2_1 import VARIANTS, run_variant
from backend.evaluation.study_ledger import StudyLedger
from backend.evolution.discovery_v2_1 import digest, encode, run
from backend.evolution.environment import current_search_environment
from backend.ml.data_validation import validate_classification_inputs, validate_feature_columns
from backend.ml.fingerprints import fingerprint_classification_data


ROOT = Path(__file__).resolve().parents[2]


def implementation_hash():
    names = (
        "backend/evolution/environment.py",
        "backend/models/environment.py",
        "backend/ai/factory.py",
        "backend/ai/ollama.py",
        "backend/ai/openai_client.py",
        "backend/ai/anthropic_client.py",
        "backend/ai/hosted_common.py",
        "backend/ai/response_metadata.py",
        "backend/evolution/discovery_v2_1.py",
        "backend/evaluation/research_variants_v2_1.py",
        "backend/evaluation/bounded_research_v2_1.py",
        "backend/evaluation/fold_worker_v2.py",
        "backend/evolution/population_v2.py",
        "backend/evolution/population_v2_1.py",
        "backend/evolution/context_v2.py",
        "backend/evolution/guidance_request_v2_1.py",
        "backend/evolution/novelty_v2_1.py",
        "backend/evaluation/result_validation_v2_1.py",
        "backend/evaluation/study_ledger.py",
        "backend/ml/data_validation.py",
        "backend/ml/fingerprints.py",
    )
    return digest({name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names})


def build_plan(X, y, *, variant, provider=None, timeout_seconds=1800, **controls):
    if variant not in VARIANTS:
        raise ValueError("Unknown variant")
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Invalid whole-arm timeout")
    parameters = inspect.signature(run).parameters
    allowed = set(parameters) - {"X", "y", "mode", "client", "measured_feedback", "deadline_at"}
    if set(controls) - allowed or not {"numeric_columns", "categorical_columns"} <= set(controls):
        raise ValueError("Invalid or missing controls")
    options = {name: copy.deepcopy(controls.get(name, parameters[name].default)) for name in allowed}
    options["fit_timeout_seconds"] = controls.get("fit_timeout_seconds", 30)
    fit_timeout = options["fit_timeout_seconds"]
    if type(fit_timeout) not in (int, float) or not math.isfinite(fit_timeout) or fit_timeout <= 0:
        raise ValueError("Bounded plans require a positive fold timeout")
    for name, minimum in (("seed", 0), ("folds", 2), ("max_fits", 1), ("max_calls", 0), ("pool_limit", 1),
                          ("population_size", 5), ("tournament_size", 1), ("max_request_bytes", 1)):
        if type(options[name]) is not int or options[name] < minimum:
            raise ValueError("Invalid integer control")
    if options["max_request_bytes"] > 1048576:
        raise ValueError("Request byte limit exceeds the supported maximum")
    if not options["tournament_size"] <= options["population_size"] <= 720:
        raise ValueError("Invalid population or tournament size")
    if options["seed"] > 2**32-1 or options["pool_limit"] > 50 or options["max_fits"] < 5*options["folds"]:
        raise ValueError("Invalid seed, pool limit or warm-start budget")
    value = options["provider_timeout"]
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid provider timeout")
    errors = validate_classification_inputs(X, y) + validate_feature_columns(
        X, numeric_columns=options["numeric_columns"], categorical_columns=options["categorical_columns"])
    if errors or y.value_counts().min() < options["folds"]:
        raise ValueError("Invalid development data or fold count")
    guided = VARIANTS[variant][0] in {"pool", "proposal"}
    if guided:
        if not isinstance(provider, dict) or set(provider) != {"provider", "model", "generation_options"}:
            raise ValueError("Explicit Ollama configuration required")
        if provider["provider"] != "ollama":
            raise ValueError("This execution wrapper currently supports Ollama only")
        from backend.ai.factory import create_llm_client
        create_llm_client(**provider, timeout_seconds=options["provider_timeout"])
    elif provider is not None:
        raise ValueError("Non-LLM arms must have no provider")
    plan = dict(protocol="bounded-research-v2.1/1.0", variant=variant, controls=options,
                provider=copy.deepcopy(provider), timeout_seconds=timeout_seconds,
                dataset=fingerprint_classification_data(X, y),
                environment=copy.deepcopy(current_search_environment()),
                implementation_sha256=implementation_hash(),
                maximum_fits=options["max_fits"], maximum_calls=options["max_calls"] if guided else 0,
                maximum_selection_opportunities=(0 if VARIANTS[variant][0] == "evolution"
                     else options["max_calls"]))
    plan["plan_sha256"] = digest(plan)
    return plan


def create_ledger(root, plans):
    if not isinstance(plans, list) or not plans:
        raise ValueError("A finite plan list is required")
    for plan in plans:
        body = {k: v for k, v in plan.items() if k != "plan_sha256"}
        if (digest(body) != plan.get("plan_sha256")
                or plan.get("environment") != current_search_environment()
                or plan.get("implementation_sha256") != implementation_hash()
                or plan.get("protocol") != "bounded-research-v2.1/1.0"
                or plan.get("variant") not in VARIANTS
                or type(plan.get("maximum_selection_opportunities")) is not int
                or plan["maximum_selection_opportunities"] !=
                    (0 if VARIANTS[plan["variant"]][0] == "evolution"
                     else plan["controls"]["max_calls"])):
            raise ValueError("Invalid or changed plan")
    manifest = dict(schema_version="1.0", study_id="bounded-research-v2.1",
                    configuration={"plans": copy.deepcopy(plans)},
                    batches=[dict(key=p["plan_sha256"], fits=p["maximum_fits"], calls=p["maximum_calls"]) for p in plans],
                    total_fit_cap=sum(p["maximum_fits"] for p in plans),
                    total_call_cap=sum(p["maximum_calls"] for p in plans))
    from backend.evaluation.study_ledger import _validate_manifest
    _validate_manifest(manifest)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    return StudyLedger.create(root, manifest)


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(encode(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _child(path, plan, X, y, deadline):
    try:
        if implementation_hash() != plan["implementation_sha256"]:
            raise ValueError("Implementation changed")
        if plan.get("environment") != current_search_environment():
            raise ValueError("Environment changed before worker execution")
        client = None
        if plan["provider"] is not None:
            from backend.ai.factory import create_llm_client
            client = create_llm_client(**plan["provider"], timeout_seconds=plan["controls"]["provider_timeout"])
        result = run_variant(X, y, variant=plan["variant"], client=client,
                             deadline_at=deadline, **plan["controls"])
        environment = current_search_environment()
        if environment != plan["environment"]:
            raise ValueError("Environment changed during worker execution")
        _write(path, dict(status="completed", result=result, environment=environment))
    except Exception as error:
        _write(path, dict(status="worker_error", error_type=type(error).__name__))


def _execute(path, plan, X, y):
    deadline = time.monotonic() + plan["timeout_seconds"]
    process = mp.get_context("spawn").Process(target=_child, args=(path, plan, X, y, deadline), daemon=False)
    try:
        process.start()
        process.join(max(0, deadline - time.monotonic()))
        if process.is_alive():
            return {"status": "timed_out"}
        if not Path(path).is_file():
            return {"status": "worker_exited_without_result"}
        return json.loads(Path(path).read_text(encoding="utf-8"))
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join(2)
            if process.is_alive():
                raise RuntimeError("Worker cleanup failed; reservation retained")
            process.close()


def execute_reserved(root, plan, X, y):
    # Preflight before reserving resources or starting a child.
    rebuilt = build_plan(X, y, variant=plan["variant"], provider=plan["provider"],
                         timeout_seconds=plan["timeout_seconds"], **plan["controls"])
    if rebuilt != plan:
        raise ValueError("Data, implementation or controls changed")
    ledger = StudyLedger(root)
    if plan not in ledger.manifest["configuration"]["plans"]:
        raise ValueError("Plan not in frozen ledger")
    reservation = ledger.reserve(plan["plan_sha256"])
    message_path = Path(root) / (plan["plan_sha256"] + ".worker.json")
    try:
        message = _execute(message_path, plan, X, y)
        if message.get("status") != "completed":
            return ledger.record_outcome(reservation, status="inconclusive", evidence=message)
        if (message.get("environment") != plan["environment"]
                or current_search_environment() != plan["environment"]):
            raise ValueError("Worker environment does not match plan")
        result = message["result"]
        from backend.evaluation.result_validation_v2_1 import validate_result
        validate_result(result, X, y, variant=plan["variant"], controls=plan["controls"])
        body = {k: v for k, v in result.items() if k != "result_sha256"}
        if digest(body) != result.get("result_sha256") or result.get("research_variant") != plan["variant"]:
            raise ValueError("Invalid worker result")
        fits, calls = result["actual_fits"], result["actual_calls"]
        opportunities = result["selection_opportunities"]
        if (type(fits) is not int or not 0 <= fits <= plan["maximum_fits"] or
                type(calls) is not int or not 0 <= calls <= plan["maximum_calls"] or
                type(opportunities) is not int or not 0 <= opportunities <= plan["maximum_selection_opportunities"]):
            raise ValueError("Invalid worker accounting")
        return ledger.record_outcome(reservation, status="completed", actual_fits=fits,
                                     actual_calls=calls, evidence={"result_sha256": result["result_sha256"],
                                                                 "worker_file": message_path.name,
                                                                 "selection_opportunities": opportunities})
    except Exception as error:
        return ledger.record_outcome(reservation, status="failed",
                                     evidence={"error_type": type(error).__name__})
