from backend.ml.selection_metrics import resolve_metric
from copy import deepcopy
from math import isfinite
import json

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.llm_feedback import build_llm_feedback


def build_compact_llm_feedback(measured, failed, *, limit=5, selection_metric="f1_macro"):
    """Summarize measured evidence without repeating full configurations."""
    selection_metric = resolve_metric("classification", selection_metric)
    legacy = build_llm_feedback(measured, failed, limit=limit, selection_metric=selection_metric)
    for entry in measured:
        score = entry.get("metrics", {}).get(selection_metric)
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not isfinite(score)
            or not 0 <= score <= 1
            or type(entry.get("converged")) is not bool
        ):
            raise ValueError("Compact feedback requires valid measured results.")

    selected = (
        legacy["best_converged"]
        + legacy["recent_measured"]
        + legacy["recent_failures"]
    )
    pipelines = {}
    for entry in selected:
        pipeline = entry["pipeline"]
        identifier = memory_record_hash(pipeline)
        pipelines.setdefault(identifier, deepcopy(pipeline))

    def fixed_part(pipeline):
        fixed = deepcopy(pipeline)
        del fixed["model"]
        del fixed["preprocessing"]["numeric"]["scaler"]
        return fixed

    shared_fixed = None
    if pipelines:
        fixed_values = [fixed_part(item) for item in pipelines.values()]
        if all(item == fixed_values[0] for item in fixed_values):
            shared_fixed = fixed_values[0]

    configurations = {}
    for identifier, pipeline in pipelines.items():
        if shared_fixed is None:
            configurations[identifier] = {"pipeline": deepcopy(pipeline)}
        else:
            configurations[identifier] = {
                "model": deepcopy(pipeline["model"]),
                "numeric_scaler": pipeline["preprocessing"]["numeric"]["scaler"],
            }

    def measurement(entry):
        return {
            "pipeline_id": memory_record_hash(entry["pipeline"]),
            selection_metric: entry[selection_metric],
            "converged": entry["converged"],
        }

    known_error_types = {
        "TimeoutError", "ValueError", "RuntimeError",
        "TypeError", "MemoryError", "OSError",
    }
    failures = [
        {
            "pipeline_id": memory_record_hash(entry["pipeline"]),
            "error_type": (
                entry.get("error_type")
                if entry.get("error_type") in known_error_types
                else "other"
            ),
        }
        for entry in legacy["recent_failures"]
    ]

    diagnostics = {}
    selected_ids = set(pipelines)
    for entry in measured:
        identifier = memory_record_hash(entry["pipeline"])
        if identifier not in selected_ids:
            continue
        convergence_warning = any(
            isinstance(warning, dict)
            and warning.get("category") == "ConvergenceWarning"
            for warning in entry.get("warnings", [])
        )
        if entry["converged"] is False and convergence_warning:
            detail = {"warning_categories": ["ConvergenceWarning"]}
            pipeline = entry["pipeline"]
            if (
                pipeline["model"]["name"] == "logistic_regression"
                and pipeline["preprocessing"]["numeric"]["scaler"] == "none"
            ):
                detail["hint"] = (
                    "Consider standard scaling within the allowed grid; "
                    "improvement is not guaranteed."
                )
            diagnostics[identifier] = detail

    result = {
        "format": "compact_measured_feedback_v1",
        "measured_count": legacy["measured_count"],
        "failed_count": legacy["failed_count"],
        "shared_fixed_configuration": shared_fixed,
        "configurations": configurations,
        "best_converged": [
            measurement(entry) for entry in legacy["best_converged"]
        ],
        "recent_measured": [
            measurement(entry) for entry in legacy["recent_measured"]
        ],
        "recent_failures": failures,
        "diagnostics": diagnostics,
        "instruction": legacy["instruction"],
        "failure_detail_policy": "error_type_only_no_raw_messages",
    }
    json.dumps(result, allow_nan=False)
    return result


def validate_feedback_format_history(configuration: dict, result: dict) -> None:
    """Check agreement between declared, returned, and generation formats."""
    declared = configuration.get("llm_feedback_format", "legacy")
    recorded = result.get("llm_feedback_format", "legacy")
    for value in (declared, recorded):
        if not isinstance(value, str) or value not in {"legacy", "compact"}:
            raise ValueError("Unknown recorded LLM feedback format.")
    if declared != recorded:
        raise ValueError("LLM feedback format differs from configuration.")
    for generation in result["history"]:
        if recorded == "compact":
            if generation.get("llm_feedback_format") != "compact":
                raise ValueError("Compact feedback requires matching generation records.")
        elif "llm_feedback_format" in generation:
            raise ValueError("Legacy feedback history contains a compact-format marker.")
