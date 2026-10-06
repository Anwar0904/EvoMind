from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from backend.core.config import settings
from backend.evaluation.study_reporting import build_study_report
from backend.schemas.study_observability import LLMGuidanceStudyObservabilityResponse


class StudyObservabilityUnavailable(RuntimeError):
    """No initialized study evidence exists at the configured root."""


class StudyObservabilityInvalid(RuntimeError):
    """Stored study evidence cannot be validated or projected consistently."""


def _runtime_projection(manifest: dict) -> dict:
    runtime = manifest["configuration"].get("provider_runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("Invalid provider runtime snapshot.")
    configuration = runtime.get("configuration", {})
    identity = runtime.get("model_identity", {})
    if not isinstance(configuration, dict) or not isinstance(identity, dict):
        raise ValueError("Invalid provider runtime metadata.")
    return {
        "provider": configuration.get("provider"),
        "model_requested": configuration.get("model_requested"),
        "model_identity_status": identity.get("status"),
        "model_name": identity.get("model_name"),
        "model_digest": identity.get("digest"),
        "timeout_seconds": configuration.get("timeout_seconds"),
        "schema_enforcement": configuration.get("schema_enforcement"),
    }


def _project_case(row: dict) -> dict | None:
    report = row.get("report")
    if report is None:
        return None
    winner = report["attribution"]["winner"]
    fields = (
        "dataset", "joint_seed", "scores", "comparisons", "actual_fits",
        "actual_provider_calls", "recorded_provider_seconds",
        "provider_status_counts", "rejection_reason_counts", "proposal_counts",
        "limitations",
    )
    return {
        **{field: deepcopy(report[field]) for field in fields},
        "winner_pipeline_id": winner["pipeline_id"],
        "winner_llm_ancestor_proposal_ids": deepcopy(winner["llm_ancestor_proposal_ids"]),
    }


def get_llm_guidance_study_observability() -> dict:
    root = Path(settings.llm_guidance_study_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise StudyObservabilityUnavailable("LLM guidance study evidence is not available.")

    try:
        report = build_study_report(root)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Bind the runtime read to the exact manifest validated by the report builder.
        manifest_hash = hashlib.sha256(json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")).hexdigest()
        if manifest_hash != report["manifest_sha256"]:
            raise ValueError("Manifest changed after study reporting.")
        projection = {
            "schema_version": report["schema_version"],
            "study_id": report["study_id"],
            "runtime": _runtime_projection(manifest),
            "resources": {field: report[field] for field in (
                "reserved_fits", "actual_fits", "recorded_case_fits",
                "reserved_calls", "actual_calls", "recorded_case_calls",
            )},
            "batches": deepcopy(report["batches"]),
            "cases": [case for row in report["cases"] if (case := _project_case(row)) is not None],
            "summaries": deepcopy(report["summaries"]),
            "limitations": deepcopy(report["limitations"]),
        }
        # Apply the allowlist here as well as at the API boundary. In particular,
        # arbitrary batch outcome evidence and raw provider records are excluded.
        return LLMGuidanceStudyObservabilityResponse.model_validate(projection).model_dump()
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise StudyObservabilityInvalid(
            "Stored LLM guidance study evidence is invalid or inconsistent."
        ) from exc
