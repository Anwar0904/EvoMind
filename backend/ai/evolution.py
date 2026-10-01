from copy import deepcopy
from math import isfinite

from backend.ml.validation import validate_pipeline


def select_better_pipeline(
    current: dict,
    candidate: dict,
    comparison: dict,
) -> dict:
    """Keep the candidate only when its validation macro F1 improves."""
    for name, pipeline in (("current", current), ("candidate", candidate)):
        if validate_pipeline(pipeline):
            raise ValueError(f"The {name} pipeline is invalid.")

    try:
        current_f1 = comparison["baseline_metrics"]["f1_macro"]
        candidate_f1 = comparison["candidate_metrics"]["f1_macro"]
    except (TypeError, KeyError) as exc:
        raise ValueError("The comparison is missing macro F1 scores.") from exc

    for score in (current_f1, candidate_f1):
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Macro F1 scores must be finite numbers from 0 to 1.")

    accepted = candidate_f1 > current_f1
    return {
        "pipeline": deepcopy(candidate if accepted else current),
        "accepted": accepted,
        "f1_macro_gain": candidate_f1 - current_f1,
    }
