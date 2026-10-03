from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from backend.memory.assessment_records import memory_record_hash
from backend.memory.comparison_records import validate_comparison_record


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "comparison-critic.v1.schema.json"
)


def _validate_threshold(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("minimum_absolute_delta must be finite and between 0 and 1.")


def _construct_review(record: dict, threshold: float) -> dict:
    _validate_threshold(threshold)
    record = deepcopy(record)
    validate_comparison_record(record)
    reviews = []

    for comparison in record["result"]["comparisons"]:
        baseline = comparison["baseline"]
        candidate = comparison["candidate"]
        delta = comparison["f1_macro_delta"]

        if comparison["status"] == "incomplete":
            outcome = "inconclusive_failure"
            reason = (
                "At least one evaluation failed; a complete comparison "
                "is unavailable."
            )
        elif comparison["status"] == "not_converged":
            outcome = "inconclusive_nonconvergence"
            reason = (
                "At least one fit did not converge; review its diagnostics "
                "before interpreting the measured difference."
            )
        elif delta > threshold:
            outcome = "candidate_better_on_holdout"
            reason = (
                "The candidate's validation macro F1 exceeds the baseline "
                "by more than the selected absolute threshold."
            )
        elif delta < -threshold:
            outcome = "baseline_better_on_holdout"
            reason = (
                "The baseline's validation macro F1 exceeds the candidate "
                "by more than the selected absolute threshold."
            )
        else:
            outcome = "no_material_difference"
            reason = (
                "The absolute validation macro F1 difference does not "
                "exceed the selected threshold."
            )

        reviews.append({
            "hypothesis_id": comparison["hypothesis_id"],
            "comparison": comparison["comparison"],
            "outcome": outcome,
            "baseline_f1_macro": (
                baseline["metrics"]["f1_macro"]
                if baseline["metrics"] is not None else None
            ),
            "candidate_f1_macro": (
                candidate["metrics"]["f1_macro"]
                if candidate["metrics"] is not None else None
            ),
            "f1_macro_delta": delta,
            "baseline_converged": baseline["converged"],
            "candidate_converged": candidate["converged"],
            "reason": reason,
        })

    return {
        "schema_version": "1.0",
        "agent": "critic",
        "source_comparison": {
            "record_id": record["record_id"],
            "sha256": memory_record_hash(record),
        },
        "minimum_absolute_delta": threshold,
        "primary_metric": "f1_macro",
        "reviews": reviews,
        "review_required": True,
        "promotion_allowed": False,
        "generalization_assessment": "not_established",
        "leakage_assessment": "not_certified",
        "limitations": [
            "One development holdout and one seed do not establish generalization.",
            "The absolute delta threshold is not a statistical significance test.",
            "No reserved test-set evaluation is established by this review.",
            "Leakage and feature provenance require independent review.",
            "Runtime environment and code provenance are absent from this record.",
            "Record consistency does not authenticate execution or research narrative.",
            "This review does not assess model cost tradeoffs or promote a model.",
        ],
    }


def _validate_structure(review: dict) -> None:
    try:
        json.dumps(review, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Critic review must contain finite JSON.") from exc

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    error = next(
        Draft202012Validator(
            schema, format_checker=FormatChecker()
        ).iter_errors(review),
        None,
    )
    if error is not None:
        raise ValueError(f"Invalid Critic review: {error.message}")
    _validate_threshold(review["minimum_absolute_delta"])


def critique_comparison_record(
    record: dict,
    *,
    minimum_absolute_delta: float = 0.01,
) -> dict:
    """Review diagnostic reliability and differences on one holdout."""
    review = _construct_review(record, minimum_absolute_delta)
    _validate_structure(review)
    return review


def validate_comparison_critique(review: dict, record: dict) -> None:
    """Reject changed sources, classifications, metrics, and review flags."""
    snapshot = deepcopy(review)
    _validate_structure(snapshot)
    expected = _construct_review(record, snapshot["minimum_absolute_delta"])
    if memory_record_hash(snapshot) != memory_record_hash(expected):
        raise ValueError("Critic review does not match its source and threshold.")
