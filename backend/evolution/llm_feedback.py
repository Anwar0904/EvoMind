from copy import deepcopy
import json

from backend.ml.validation import validate_pipeline


def build_llm_feedback(measured: list[dict], failed: list[dict], *, limit=5):
    """Provide bounded measured evidence, including convergence and failures."""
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
            "f1_macro": entry["metrics"]["f1_macro"],
            "converged": entry["converged"],
        }

    best = sorted(
        [entry for entry in measured if entry["converged"] is True],
        key=lambda entry: entry["metrics"]["f1_macro"],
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
            )
        options = {"schema": schema}
        if timeout_seconds is not None:
            options["timeout_seconds"] = timeout_seconds
        return self.client.generate(prompt, **options)
