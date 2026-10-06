"""Measured-feedback bridge for candidate selection; no evaluation or fits."""

from copy import deepcopy
import json
from math import isfinite
from time import perf_counter

from backend.agents.comparison_execution import memory_record_hash
from backend.ai.candidate_selector import CandidateIDSelector
from backend.evolution.compact_feedback import build_compact_llm_feedback
from backend.evolution.search_space import (
    canonical_grid_candidate, validate_classification_search_space,
)


class FeedbackCandidateSelector:
    """Compose the existing feedback builder and candidate-ID selector.

    Sequential, in-memory proposal bridge. A ready result still needs an atomic
    claim and fit-budget reservation in the eventual search-loop integration.
    """

    def __init__(self, client, space, **selector_options):
        self._space = validate_classification_search_space(space)
        self._selector = CandidateIDSelector(client, self._space, **selector_options)

    @property
    def model_calls(self):
        return self._selector.model_calls

    @property
    def remaining_calls(self):
        return self._selector.remaining_calls

    def _canonical(self, pipeline):
        return canonical_grid_candidate(pipeline, self._space["candidates"])

    def _known(self, pipelines):
        if not isinstance(pipelines, list):
            raise ValueError("Known pipelines must be a list.")
        return [self._canonical(item) for item in pipelines]

    def propose(self, measured, failed, pending, *, read_current_known,
                remaining_evaluations: int, feedback_limit: int = 5,
                deadline_at: float | None = None):
        """Use caller-supplied validation records; recheck before handoff.

        read_current_known returns the complete current evaluated/failed/pending
        set after the provider response. It is a read-only callback, not a claim.
        """
        if not callable(read_current_known):
            raise ValueError("A current-known-set reader is required.")
        if deadline_at is not None and (isinstance(deadline_at, bool)
                or not isinstance(deadline_at, (int, float)) or not isfinite(deadline_at)):
            raise ValueError("deadline_at must be finite or None.")
        if type(remaining_evaluations) is not int or remaining_evaluations < 0:
            raise ValueError("remaining_evaluations must be a nonnegative integer.")
        if type(feedback_limit) is not int or not 1 <= feedback_limit <= 5:
            raise ValueError("feedback_limit must be an integer from 1 to 5.")
        if not isinstance(measured, list) or not isinstance(failed, list):
            raise ValueError("Measured and failed records must be lists.")
        checked_measured = []
        for entry in measured:
            if not isinstance(entry, dict) or not isinstance(entry.get("metrics"), dict):
                raise ValueError("Invalid measured record.")
            score = entry["metrics"].get("f1_macro")
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not isfinite(score) or not 0 <= score <= 1
                    or type(entry.get("converged")) is not bool):
                raise ValueError("Measured records require valid F1 and convergence.")
            checked_measured.append({
                "pipeline": self._canonical(entry.get("pipeline")),
                "metrics": {"f1_macro": score}, "converged": entry["converged"],
                "warnings": [{"category": "ConvergenceWarning"}]
                if isinstance(entry.get("warnings"), list) and any(
                    isinstance(warning, dict)
                    and warning.get("category") == "ConvergenceWarning"
                    for warning in entry["warnings"]) else [],
            })
        checked_failed = []
        for entry in failed:
            if not isinstance(entry, dict):
                raise ValueError("Invalid failed record.")
            checked_failed.append({
                "pipeline": self._canonical(entry.get("pipeline")),
                "error_type": entry.get("error_type")
                if isinstance(entry.get("error_type"), str) else "other",
            })
        checked_pending = self._known(pending)
        known = [entry["pipeline"] for entry in checked_measured + checked_failed]
        known += checked_pending
        feedback = build_compact_llm_feedback(
            checked_measured, checked_failed, limit=feedback_limit)
        context = {
            "schema_version": "1.0", "status": "feedback_not_ready",
            "model_called": False, "model_calls": self.model_calls,
            "remaining_calls": self.remaining_calls,
            "feedback_sha256": memory_record_hash(feedback),
            "input_known_sha256": memory_record_hash(sorted({
                memory_record_hash(item) for item in known})),
            "current_known_sha256": None,
            "selection": None, "pipeline": None, "candidate_id": None,
            "diagnostic": None,
        }
        if not remaining_evaluations:
            context["status"] = "fit_budget_exhausted"
            return context
        if not checked_measured:
            return context
        if deadline_at is not None and perf_counter() >= deadline_at:
            context["status"] = "deadline_exhausted"
            return context
        selection = self._selector.select(
            known, measured_feedback=json.dumps(feedback, sort_keys=True, allow_nan=False),
            deadline_at=deadline_at)
        context.update(selection=selection,
                       model_called=selection["model_called"],
                       model_calls=self.model_calls, remaining_calls=self.remaining_calls,
                       status=selection["status"])
        if selection["status"] != "selected":
            return context
        if deadline_at is not None and perf_counter() >= deadline_at:
            context.update(status="deadline_exhausted", diagnostic="deadline_after_selection")
            return context
        try:
            current = self._known(read_current_known())
        except Exception:
            context.update(status="admission_failed", diagnostic="current_known_unavailable")
            return context
        # Retain the initial exclusions even if the callback returns an older set.
        ids = {memory_record_hash(item) for item in known + current}
        context["current_known_sha256"] = memory_record_hash(sorted(ids))
        if selection["candidate_id"] in ids:
            context.update(status="stale_candidate", diagnostic="candidate_now_known")
            return context
        context.update(status="ready", pipeline=deepcopy(selection["pipeline"]),
                       candidate_id=selection["candidate_id"])
        return context
