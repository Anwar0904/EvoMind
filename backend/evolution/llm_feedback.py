from backend.ml.selection_metrics import resolve_metric
from copy import deepcopy
import json

from backend.ml.validation import validate_pipeline


def build_llm_feedback(measured: list[dict], failed: list[dict], *, limit=5, selection_metric="f1_macro"):
    """Provide bounded measured evidence, including convergence and failures."""
    selection_metric = resolve_metric("classification", selection_metric)
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Feedback limit must be an integer from 1 to 20.")
    if not isinstance(measured, list) or not isinstance(failed, list):
        raise ValueError("Evaluation records must be lists.")
    measured = deepcopy(measured)
    failed = deepcopy(failed)
    for entry in measured + failed:
        if not isinstance(entry, dict) or validate_pipeline(entry.get("pipeline")):
            raise ValueError("Feedback requires valid evaluated pipelines.")

    def measurement(entry):
        return {
            "pipeline": deepcopy(entry["pipeline"]),
            selection_metric: entry["metrics"][selection_metric],
            "converged": entry["converged"],
        }

    best = sorted(
        [entry for entry in measured if entry["converged"] is True],
        key=lambda entry: entry["metrics"][selection_metric],
        reverse=True,
    )[:limit]
    failures = [
        {
            "pipeline": deepcopy(entry["pipeline"]),
            **{
                key: deepcopy(entry[key])
                for key in ("code", "error", "error_type")
                if key in entry
            },
        }
        for entry in failed[-limit:]
    ]
    result = {
        "measured_count": len(measured),
        "failed_count": len(failed),
        "best_converged": [measurement(entry) for entry in best],
        "recent_measured": [measurement(entry) for entry in measured[-limit:]],
        "recent_failures": failures,
        "instruction": (
            "Use measured evidence to propose a new configuration. "
            "Do not repeat evaluated pipelines. Non-converged scores require "
            "review. Holdout differences do not establish generalization."
        ),
    }
    json.dumps(result, allow_nan=False)
    return result



def build_compact_novelty_context(excluded_pipelines, *, limit=20):
    """Describe recent exclusions without repeating shared fixed settings."""
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Novelty context limit must be from 1 to 20.")
    if not isinstance(excluded_pipelines, list):
        raise ValueError("Known configurations must be a list.")
    known = deepcopy(excluded_pipelines)
    if any(validate_pipeline(pipeline) for pipeline in known):
        raise ValueError("Known configurations must be valid pipelines.")

    selected = known[-limit:]

    def fixed_part(pipeline):
        fixed = deepcopy(pipeline)
        del fixed["model"]
        del fixed["preprocessing"]["numeric"]["scaler"]
        return fixed

    shared_fixed = None
    if selected:
        fixed = fixed_part(selected[0])
        if all(fixed_part(pipeline) == fixed for pipeline in selected):
            shared_fixed = fixed

    configurations = [
        (
            {
                "model": deepcopy(pipeline["model"]),
                "numeric_scaler":
                    pipeline["preprocessing"]["numeric"]["scaler"],
            }
            if shared_fixed is not None
            else {"pipeline": deepcopy(pipeline)}
        )
        for pipeline in selected
    ]
    result = {
        "format": "compact_known_configurations_v1",
        "known_count": len(known),
        "shown_count": len(selected),
        "omitted_count": len(known) - len(selected),
        "shared_fixed_configuration": shared_fixed,
        "configurations": configurations,
    }
    json.dumps(result, allow_nan=False)
    return result


class NoveltyConstrainedClient:
    """Expose known configurations to the model and exclude them in its schema."""

    def __init__(self, client, excluded_pipelines, *, feedback_format="legacy"):
        if (
            not isinstance(feedback_format, str)
            or feedback_format not in {"legacy", "compact"}
        ):
            raise ValueError("Unknown LLM feedback format.")
        self.feedback_format = feedback_format
        self.client = client
        self.excluded_pipelines = deepcopy(excluded_pipelines)

    def generate(self, prompt, *, schema=None, timeout_seconds=None):
        schema = deepcopy(schema)
        if not isinstance(schema, dict):
            raise ValueError("A proposal response schema is required.")
        schema.setdefault("allOf", []).append({
            "not": {"enum": deepcopy(self.excluded_pipelines)}
        })
        original_prompt = prompt
        recent = self.excluded_pipelines[-20:]
        prompt = (
            prompt
            + "\nDo not return an already known configuration. "
            + "The response schema excludes the full known set. "
            + "Recent known configurations: "
            + json.dumps(recent, sort_keys=True, allow_nan=False)
        )
        if self.feedback_format == "compact":
            prompt = (
                original_prompt
                + "\nDo not return an already known configuration. "
                + "The response schema excludes the full known set of "
                + str(len(self.excluded_pipelines))
                + " configurations. Follow those exclusions."
                + " Known configurations include evaluated, failed, and pending "
                + "candidates supplied by the search."
                + " The compact list below combines each model and numeric_scaler "
                + "with shared_fixed_configuration; otherwise pipeline is complete."
                + " Do not copy a listed combination, even if it has the best score."
                + " A different numeric spelling or key order is not a new configuration."
                + " Choose an allowed configuration differing in at least one actual "
                + "setting from every excluded configuration."
                + " The list may omit older entries; obey the full schema exclusions."
                + " Return one complete pipeline JSON, not this compact representation."
                + "\nKnown configuration context: "
                + json.dumps(
                    build_compact_novelty_context(self.excluded_pipelines),
                    sort_keys=True, allow_nan=False,
                )
            )
        options = {"schema": schema}
        if timeout_seconds is not None:
            options["timeout_seconds"] = timeout_seconds
        return self.client.generate(prompt, **options)
