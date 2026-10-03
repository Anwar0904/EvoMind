from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from backend.agents.comparison_execution import _check_diagnostics
from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.experiment_planner import validate_comparison_plan
from backend.memory.assessment_records import memory_record_hash
from backend.memory.storage import LocalMemoryStore
from backend.ml.fingerprints import fingerprint_classification_data


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "comparison-record.v1.schema.json"
)


def validate_comparison_record(record: dict) -> None:
    """Validate sources, diagnostic states, counts, and computed deltas."""
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Comparison record must contain finite JSON.") from exc

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    error = next(
        Draft202012Validator(
            schema, format_checker=FormatChecker()
        ).iter_errors(record),
        None,
    )
    if error is not None:
        raise ValueError(f"Invalid comparison record: {error.message}")

    if str(UUID(record["record_id"])) != record["record_id"]:
        raise ValueError("record_id must be a canonical UUID.")
    timestamp = datetime.fromisoformat(
        record["created_at"].replace("Z", "+00:00")
    )
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("created_at must include a timezone.")
    for field in ("dataset_version_id", "evaluation_protocol_id"):
        if not record[field].strip():
            raise ValueError(f"{field} must not be blank.")

    plan = record["plan"]
    result = record["result"]
    assessment = record["assessment"]
    validate_comparison_plan(
        plan, record["research"], assessment, record["reference_pipeline"]
    )
    if result["plan_sha256"] != memory_record_hash(plan):
        raise ValueError("Execution result does not match the recorded plan.")
    if (
        result["settings"] != plan["settings"]
        or result["primary_metric"] != plan["primary_metric"]
    ):
        raise ValueError("Execution controls do not match the plan.")

    fingerprint = result["development_fingerprint"]
    profile = assessment["profile"]
    if (
        fingerprint["rows"] != profile["row_count"]
        or fingerprint["feature_count"] != profile["column_count"]
    ):
        raise ValueError("Execution fingerprint dimensions differ from assessment.")

    if len(result["comparisons"]) != len(plan["comparisons"]):
        raise ValueError("Execution comparison count differs from the plan.")

    completed = 0
    failed = 0
    for expected, comparison in zip(
        plan["comparisons"], result["comparisons"], strict=True
    ):
        for field in ("hypothesis_id", "comparison"):
            if comparison[field] != expected[field]:
                raise ValueError("Execution comparisons do not match plan ordering.")

        for role in ("baseline", "candidate"):
            evaluation = comparison[role]
            if isinstance(evaluation["duration_seconds"], bool):
                raise ValueError("Evaluation duration must be numeric.")
            if evaluation["status"] == "completed":
                _check_diagnostics(evaluation)
                if evaluation["error"] is not None:
                    raise ValueError("Completed evaluations cannot contain errors.")
                completed += 1
            else:
                if (
                    evaluation["metrics"] is not None
                    or evaluation["converged"] is not None
                    or evaluation["warnings"] != []
                    or evaluation["error"] is None
                ):
                    raise ValueError("Failed evaluation diagnostics are inconsistent.")
                failed += 1

        baseline = comparison["baseline"]
        candidate = comparison["candidate"]
        both_completed = (
            baseline["status"] == "completed"
            and candidate["status"] == "completed"
        )
        if not both_completed:
            expected_status = "incomplete"
            expected_delta = None
        else:
            expected_status = (
                "completed"
                if baseline["converged"] and candidate["converged"]
                else "not_converged"
            )
            expected_delta = (
                candidate["metrics"]["f1_macro"]
                - baseline["metrics"]["f1_macro"]
            )
        if comparison["status"] != expected_status:
            raise ValueError("Comparison status contradicts evaluation diagnostics.")
        if comparison["f1_macro_delta"] != expected_delta:
            raise ValueError("Comparison macro F1 delta is inconsistent.")

    expected_counts = {
        "attempted_evaluations": completed + failed,
        "completed_evaluations": completed,
        "failed_evaluations": failed,
    }
    for field, expected in expected_counts.items():
        if type(result[field]) is not int or result[field] != expected:
            raise ValueError(f"Inconsistent execution count: {field}")
    if completed + failed != plan["planned_evaluations"]:
        raise ValueError("Attempted evaluations differ from the complete plan.")
    if isinstance(result["duration_seconds"], bool):
        raise ValueError("Execution duration must be numeric.")


def verify_comparison_record(
    record: dict,
    X: pd.DataFrame,
    y: pd.Series,
) -> None:
    """Verify recorded input identity and recomputed live assessment."""
    validate_comparison_record(record)
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")
    features = X.copy(deep=True)
    target = y.copy(deep=True)
    actual = fingerprint_classification_data(features, target)
    if actual != record["result"]["development_fingerprint"]:
        raise ValueError("Development data differs from the execution fingerprint.")

    settings = record["plan"]["settings"]
    assessment = assess_classification_dataset(
        features, target,
        validation_fraction=settings["validation_fraction"],
        random_seed=settings["random_seed"],
    )
    if memory_record_hash(assessment) != record["plan"]["assessment_sha256"]:
        raise ValueError("Recomputed assessment differs from the recorded source.")


def build_comparison_record(
    result: dict,
    plan: dict,
    research: dict,
    assessment: dict,
    reference_pipeline: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    dataset_version_id: str,
    evaluation_protocol_id: str,
    record_id: str | None = None,
) -> dict:
    """Build a verified independent snapshot of a completed execution attempt."""
    record = {
        "schema_version": "1.0",
        "kind": "controlled_comparison",
        "record_id": str(uuid4()) if record_id is None else record_id,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_version_id": dataset_version_id,
        "evaluation_protocol_id": evaluation_protocol_id,
        "assessment": deepcopy(assessment),
        "research": deepcopy(research),
        "reference_pipeline": deepcopy(reference_pipeline),
        "plan": deepcopy(plan),
        "result": deepcopy(result),
    }
    verify_comparison_record(record, X, y)
    return record


def save_comparison_record(record: dict, store: LocalMemoryStore) -> Path:
    snapshot = deepcopy(record)
    validate_comparison_record(snapshot)
    return store.save(snapshot)


def load_comparison_record(record_id: str, store: LocalMemoryStore) -> dict:
    record = store.load(record_id)
    validate_comparison_record(record)
    return record
