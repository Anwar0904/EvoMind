"""Read-only development-study reporting; no searches or provider requests."""
from collections import Counter
from copy import deepcopy
import json
from math import isfinite

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.llm_attribution import build_llm_attribution


STRATEGIES = ("random", "mutation_only", "llm_guided")


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Resource counts must be nonnegative integers.")
    return value


def _score(value):
    if value is None:
        return None
    if (
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not isfinite(value) or not 0 <= value <= 1
    ):
        raise ValueError("Scores must be finite values between zero and one.")
    return value


def build_study_case_report(case):
    """Describe one saved case without inferring causal LLM benefit."""
    source = deepcopy(case)
    if not isinstance(source, dict):
        raise ValueError("Case must be an object.")
    json.dumps(source, allow_nan=False)
    dataset = source.get("dataset")
    seed = source.get("joint_seed")
    if (
        not isinstance(dataset, str) or not dataset.strip()
        or type(seed) is not int or seed < 0
    ):
        raise ValueError("Case identity is invalid.")
    strategies = source.get("strategies")
    scores = source.get("best_f1_macro")
    if (
        not isinstance(strategies, dict) or set(strategies) != set(STRATEGIES)
        or not isinstance(scores, dict) or set(scores) != set(STRATEGIES)
    ):
        raise ValueError("Case requires all three strategy results and scores.")
    scores = {name: _score(scores[name]) for name in STRATEGIES}
    fits = {
        name: _count(strategies[name]["total_evaluations"])
        for name in STRATEGIES
    }
    attribution = build_llm_attribution(strategies["llm_guided"])
    winner = attribution["winner"]
    if (winner["pipeline_id"] is None) != (scores["llm_guided"] is None):
        raise ValueError("Guided winner and score availability disagree.")
    if winner["metrics"] is not None:
        if _score(winner["metrics"]["f1_macro"]) != scores["llm_guided"]:
            raise ValueError("Guided winner score differs from recorded history.")

    llm = source.get("llm")
    if not isinstance(llm, dict) or not isinstance(llm.get("calls"), list):
        raise ValueError("Case requires provider-call records.")
    calls = llm["calls"]
    if any(
        not isinstance(call, dict) or type(call.get("model_called")) is not bool
        for call in calls
    ):
        raise ValueError("Provider-call records require explicit call status.")
    actual_calls = _count(llm.get("actual_model_calls"))
    called = [call for call in calls if call["model_called"]]
    if len(called) != actual_calls:
        raise ValueError("Provider-call count differs from its records.")
    durations = []
    for call in called:
        value = call.get("duration_seconds")
        if (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value < 0
        ):
            raise ValueError("Provider duration is invalid.")
        durations.append(value)

    proposals = attribution["proposals"]
    admitted = [proposal for proposal in proposals if proposal["admitted"]]
    comparisons = []
    for baseline in ("mutation_only", "random"):
        missing = [
            name for name in ("llm_guided", baseline) if scores[name] is None
        ]
        delta = (
            scores["llm_guided"] - scores[baseline] if not missing else None
        )
        comparisons.append({
            "baseline": baseline,
            "usable": not missing,
            "excluded_reason": "missing_champion" if missing else None,
            "missing_strategies": missing,
            "llm_minus_baseline": delta,
        })

    return {
        "schema_version": "1.0",
        "dataset": dataset,
        "joint_seed": seed,
        "source_case_sha256": memory_record_hash(source),
        "scores": scores,
        "comparisons": comparisons,
        "actual_fits_by_strategy": fits,
        "actual_fits": sum(fits.values()),
        "actual_provider_calls": actual_calls,
        "recorded_provider_seconds": sum(durations),
        "provider_status_counts": dict(Counter(
            call.get("status", "unavailable") for call in called
        )),
        "rejection_reason_counts": dict(Counter(
            call["rejection_reason"] for call in called
            if call.get("rejection_reason") is not None
        )),
        "provider_response_metadata": [
            deepcopy(call.get("provider_response_metadata")) for call in called
        ],
        "proposal_counts": {
            "attempts": len(proposals),
            "admitted": len(admitted),
            "admitted_completed": sum(
                p["evaluation_status"] == "completed" for p in admitted
            ),
            "admitted_failed": sum(
                p["evaluation_status"] == "failed" for p in admitted
            ),
            "admitted_without_recorded_evaluation": sum(
                p["evaluation_status"] == "not_recorded" for p in admitted
            ),
            "admitted_completed_nonconverged": sum(
                p["evaluation_status"] == "completed"
                and p["converged"] is False for p in admitted
            ),
        },
        "attribution": attribution,
        "limitations": [
            "Recorded ancestry does not establish causal benefit.",
            "Missing scores remain missing rather than being replaced by zero.",
            "Terminal evaluations outside completed history remain unattributed.",
            "Unavailable provider metadata is not estimated.",
        ],
    }


def build_study_report(root):
    """Read a stable ledger snapshot and account for every planned case."""
    import hashlib
    from pathlib import Path
    import re
    from statistics import mean, stdev
    from uuid import UUID

    from backend.evaluation.study_ledger import StudyLedger

    root = Path(root)
    snapshots = {}

    def read(path):
        raw = path.read_bytes() if path.exists() else None
        snapshots[path] = raw
        if raw is None:
            return None
        def reject_constant(value):
            raise ValueError("Study artifacts require finite JSON.")
        return json.loads(raw, parse_constant=reject_constant)

    def digest(value):
        content = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    manifest = read(root / "manifest.json")
    ledger = StudyLedger(root)
    if manifest != ledger.manifest:
        raise ValueError("Manifest changed during reporting.")
    manifest_hash = digest(manifest)
    controls = manifest["configuration"].get("benchmark_controls")
    if not isinstance(controls, dict):
        raise ValueError("Study requires frozen benchmark controls.")
    seeds = controls.get("seeds")
    if (
        not isinstance(seeds, list) or not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Study seeds must be unique nonnegative integers.")
    max_fits = _count(controls.get("max_evaluations"))
    max_calls = _count(controls.get("max_llm_calls"))

    expected_ledger_files = set()
    rows = []
    batches = []
    directories = {}

    for plan in manifest["batches"]:
        dataset = plan["key"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", dataset):
            raise ValueError("Dataset identity is unsafe for artifact names.")
        key_hash = hashlib.sha256(dataset.encode("utf-8")).hexdigest()
        claim_path = root / f"{key_hash}.reservation.json"
        outcome_path = root / f"{key_hash}.outcome.json"
        expected_ledger_files.update((claim_path, outcome_path))
        claim = read(claim_path)
        outcome = read(outcome_path)
        status = "not_started"
        destination = None
        actual_fits = actual_calls = 0

        if claim is None and outcome is not None:
            raise ValueError("Outcome exists without its reservation.")
        if claim is not None:
            if (
                not isinstance(claim, dict)
                or claim.get("schema_version") != "1.0"
                or claim.get("manifest_sha256") != manifest_hash
                or claim.get("batch") != plan
                or claim.get("accounting") != "full_batch_caps_permanently_reserved"
            ):
                raise ValueError("Reservation differs from the frozen plan.")
            identifier = claim.get("reservation_id")
            if not isinstance(identifier, str) or str(UUID(identifier)) != identifier:
                raise ValueError("Reservation identity is invalid.")
            destination = root / "results" / identifier
            status = "reserved_without_outcome"
            actual_fits = actual_calls = None
            if outcome is not None:
                if (
                    not isinstance(outcome, dict)
                    or outcome.get("schema_version") != "1.0"
                    or outcome.get("reservation_sha256") != digest(claim)
                    or outcome.get("batch_key") != dataset
                    or outcome.get("reserved_fits") != plan["fits"]
                    or outcome.get("reserved_calls") != plan["calls"]
                    or outcome.get("status") not in (
                        "completed", "failed", "inconclusive"
                    )
                ):
                    raise ValueError("Outcome differs from its reservation.")
                status = outcome["status"]
                actual_fits = outcome.get("actual_fits")
                actual_calls = outcome.get("actual_calls")
                for value, cap in (
                    (actual_fits, plan["fits"]), (actual_calls, plan["calls"])
                ):
                    if value is not None and _count(value) > cap:
                        raise ValueError("Outcome usage exceeds the batch cap.")
                if status == "completed" and (
                    actual_fits is None or actual_calls is None
                ):
                    raise ValueError("Completed outcome requires actual usage.")

        saved_cases = []
        batch_rows = []
        if destination is not None:
            expected_names = {
                f"{dataset}-seed-{seed}.json" for seed in seeds
            } | {"summary.json"}
            found = set(destination.glob("*.json"))
            directories[destination] = found
            if any(path.name not in expected_names for path in found):
                raise ValueError("Batch contains an unplanned JSON artifact.")

        for seed in seeds:
            raw_case = (
                read(destination / f"{dataset}-seed-{seed}.json")
                if destination is not None else None
            )
            report = None
            if raw_case is not None:
                if (
                    raw_case.get("dataset") != dataset
                    or type(raw_case.get("joint_seed")) is not int
                    or raw_case["joint_seed"] != seed
                ):
                    raise ValueError("Saved case identity differs from the plan.")
                report = build_study_case_report(raw_case)
                if (
                    any(value > max_fits for value in
                        report["actual_fits_by_strategy"].values())
                    or report["actual_provider_calls"] > max_calls
                ):
                    raise ValueError("Saved case usage exceeds its frozen caps.")
                saved_cases.append(raw_case)
            elif status == "completed":
                raise ValueError("Completed batch is missing a planned case.")

            row = {
                "dataset": dataset,
                "joint_seed": seed,
                "batch_status": status,
                "case_status": "saved" if report is not None else "not_recorded",
                "report": report,
                "comparisons": (
                    deepcopy(report["comparisons"]) if report is not None else [{
                        "baseline": baseline,
                        "usable": False,
                        "excluded_reason": "case_not_recorded",
                        "missing_strategies": list(STRATEGIES),
                        "llm_minus_baseline": None,
                    } for baseline in ("mutation_only", "random")]
                ),
            }
            rows.append(row)
            batch_rows.append(row)

        summary = read(destination / "summary.json") if destination else None
        if summary is not None:
            if (
                not isinstance(summary, dict)
                or summary.get("cases") != saved_cases
            ):
                raise ValueError("Summary and per-case artifacts disagree.")
        if status == "completed" and summary is None:
            raise ValueError("Completed batch is missing its summary.")
        observed_fits = sum(
            row["report"]["actual_fits"] for row in batch_rows
            if row["report"] is not None
        )
        observed_calls = sum(
            row["report"]["actual_provider_calls"] for row in batch_rows
            if row["report"] is not None
        )
        if observed_fits > plan["fits"] or observed_calls > plan["calls"]:
            raise ValueError("Recorded cases exceed the reserved batch budget.")
        if summary is not None and (
            summary.get("actual_fit_evaluations") != observed_fits
            or summary.get("actual_model_calls") != observed_calls
        ):
            raise ValueError("Summary usage differs from recorded cases.")
        if (
            actual_fits is not None and actual_fits < observed_fits
            or actual_calls is not None and actual_calls < observed_calls
        ):
            raise ValueError("Outcome usage is below its recorded cases.")
        if status == "completed" and (
            actual_fits != observed_fits or actual_calls != observed_calls
        ):
            raise ValueError("Completed outcome usage differs from its cases.")

        batches.append({
            "dataset": dataset,
            "status": status,
            "started_at": claim.get("started_at") if claim else None,
            "finished_at": outcome.get("finished_at") if outcome else None,
            "outcome_evidence": deepcopy(outcome.get("evidence")) if outcome else None,
            "reserved_fits": plan["fits"] if claim else 0,
            "reserved_calls": plan["calls"] if claim else 0,
            "actual_fits": actual_fits,
            "actual_calls": actual_calls,
            "recorded_case_fits": observed_fits,
            "recorded_case_calls": observed_calls,
            "planned_cases": len(seeds),
            "saved_cases": len(saved_cases),
            "missing_cases": len(seeds) - len(saved_cases),
        })

    summaries = []
    for plan in manifest["batches"]:
        selected = [row for row in rows if row["dataset"] == plan["key"]]
        for baseline in ("mutation_only", "random"):
            comparisons = [
                next(c for c in row["comparisons"] if c["baseline"] == baseline)
                for row in selected
            ]
            deltas = [
                c["llm_minus_baseline"] for c in comparisons if c["usable"]
            ]
            summaries.append({
                "dataset": plan["key"],
                "baseline": baseline,
                "planned_runs": len(selected),
                "paired_runs": len(deltas),
                "excluded_runs": len(selected) - len(deltas),
                "excluded_reason_counts": dict(Counter(
                    c["excluded_reason"] for c in comparisons if not c["usable"]
                )),
                "paired_deltas": [
                    {"joint_seed": row["joint_seed"],
                     "delta": comparison["llm_minus_baseline"],
                     "excluded_reason": comparison["excluded_reason"]}
                    for row, comparison in zip(selected, comparisons)
                ],
                "mean_llm_minus_baseline": mean(deltas) if deltas else None,
                "sample_std_delta": stdev(deltas) if len(deltas) > 1 else None,
                "llm_wins": sum(delta > 0 for delta in deltas),
                "baseline_wins": sum(delta < 0 for delta in deltas),
                "ties": sum(delta == 0 for delta in deltas),
                "practical_reference": 0.005,
            })

    report = {
        "schema_version": "1.0",
        "study_id": manifest["study_id"],
        "manifest_sha256": manifest_hash,
        "batches": batches,
        "cases": rows,
        "summaries": summaries,
        "reserved_fits": sum(b["reserved_fits"] for b in batches),
        "reserved_calls": sum(b["reserved_calls"] for b in batches),
        "actual_fits": (
            sum(b["actual_fits"] for b in batches)
            if all(b["actual_fits"] is not None for b in batches) else None
        ),
        "actual_calls": (
            sum(b["actual_calls"] for b in batches)
            if all(b["actual_calls"] is not None for b in batches) else None
        ),
        "recorded_case_fits": sum(b["recorded_case_fits"] for b in batches),
        "recorded_case_calls": sum(b["recorded_case_calls"] for b in batches),
        "limitations": [
            "Recorded case usage may omit interrupted work; it is not a refund.",
            "A reservation without an outcome does not prove work is still running.",
            "Saved partial-batch cases are included and labelled explicitly.",
            "Malformed or inconsistent artifacts stop reporting.",
            "Results are descriptive; shared data do not make seeds independent.",
            "This report performs no generation, fitting, retry, or resume.",
        ],
    }

    found_ledger_files = (
        set(root.glob("*.reservation.json")) | set(root.glob("*.outcome.json"))
    )
    if not found_ledger_files <= expected_ledger_files:
        raise ValueError("Ledger contains an unplanned batch artifact.")
    for path, original in snapshots.items():
        current = path.read_bytes() if path.exists() else None
        if current != original:
            raise ValueError("Study artifacts changed during reporting.")
    for directory, original in directories.items():
        if set(directory.glob("*.json")) != original:
            raise ValueError("Batch artifacts changed during reporting.")
    json.dumps(report, allow_nan=False)
    return report
