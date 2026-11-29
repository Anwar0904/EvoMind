from backend.ml.selection_metrics import resolve_metric
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from math import isfinite

from backend.data.csv_preparation import prepare_classification_csv
from backend.evaluation.test_partition import DevelopmentTestSplit
from backend.ml.validation import validate_pipeline


@dataclass(frozen=True)
class FrozenCSVFinalInputs:
    source_search_sha256: str
    specification: dict
    partition: DevelopmentTestSplit
    numeric_columns: list[str]
    categorical_columns: list[str]
    expected_fingerprints: dict


def prepare_csv_final_inputs(path, search_report: dict) -> FrozenCSVFinalInputs:
    """Verify saved CSV provenance and freeze its development-selected winner."""
    if not isinstance(search_report, dict):
        raise ValueError("A saved CSV search report is required.")
    try:
        encoded = json.dumps(
            search_report, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )
        snapshot = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError("Search report must contain finite JSON values.") from exc

    try:
        if (
            snapshot["schema_version"] != "1.0"
            or snapshot["mode"] != "bounded_csv_classification_search"
            or snapshot["strategy"] not in {
                "random", "mutation_only", "llm_guided",
            }
            or snapshot["reserved_test_evaluation"] != "not_performed"
            or snapshot["promotion_allowed"] is not False
        ):
            raise ValueError("Unsupported or already evaluated CSV search report.")

        provenance = snapshot["data_provenance"]
        assessment = snapshot["development_assessment"]
        controls = snapshot["controls"]
        result = snapshot["result"]
        metric = resolve_metric("classification", snapshot.get("selection_metric", "f1_macro"))
        if (snapshot.get("selection_metric", "f1_macro") != metric
                or controls.get("selection_metric", "f1_macro") != metric
                or result.get("selection_metric", "f1_macro") != metric
                or snapshot.get("selection_direction", "maximize") != "maximize"):
            raise ValueError("Selection metric metadata differs.")
        partition_settings = provenance["partition"]
        if (
            assessment["status"] != "eligible_for_search"
            or provenance["search_eligibility"] != "eligible_for_search"
            or partition_settings["assessment_scope"] != "development_only"
            or partition_settings["test_used_for_search"] is not False
        ):
            raise ValueError("Search must use eligible development data only.")

        fits = snapshot["actual_fit_evaluations"]
        cap = controls["max_evaluations"]
        if (
            type(fits) is not int or type(cap) is not int
            or not 1 <= fits <= cap
            or result["total_evaluations"] != fits
        ):
            raise ValueError("Search fit accounting is inconsistent.")

        if result["search_space"] != snapshot["search_space"]:
            raise ValueError("Search-space snapshots do not match.")

        _validate_csv_search_result(snapshot)

        ranked = (
            result["ranked"] if snapshot["strategy"] == "random"
            else result["survivors"]
        )
        if not isinstance(ranked, list) or not ranked:
            raise ValueError("Search has no eligible winner.")
        scores = []
        for entry in ranked:
            if entry["converged"] is not True:
                raise ValueError("Final selection requires converged candidates.")
            for name in ("accuracy", "f1_macro"):
                value = entry["metrics"][name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value) or not 0 <= value <= 1
                ):
                    raise ValueError("Invalid development metric.")
            scores.append(entry["metrics"][metric])
        if scores != sorted(scores, reverse=True):
            raise ValueError("Candidates are not ranked by the selected development metric.")

        specification = result["best_pipeline"]
        if (
            specification != ranked[0]["pipeline"]
            or validate_pipeline(specification)
        ):
            raise ValueError("Saved winner does not match the first candidate.")

        features = assessment["feature_recommendations"]
        for name in ("numeric_columns", "categorical_columns"):
            if controls[name] != features[name]:
                raise ValueError("Search features do not match its assessment.")
        if (
            controls["validation_fraction"]
            != partition_settings["validation_fraction"]
            or controls["random_seed"]
            != partition_settings["validation_seed"]
        ):
            raise ValueError("Validation controls do not match recorded partitions.")

        prepared = prepare_classification_csv(
            path,
            target_column=provenance["target_column"],
            numeric_columns=provenance["numeric_conversion"]["numeric_columns"],
            test_fraction=partition_settings["test_fraction"],
            test_seed=partition_settings["test_seed"],
            validation_fraction=partition_settings["validation_fraction"],
            validation_seed=partition_settings["validation_seed"],
            **provenance["limits"],
        )
        if prepared.provenance != provenance:
            raise ValueError("CSV source or reconstructed partitions changed.")
        if prepared.assessment != assessment:
            raise ValueError("Reconstructed development assessment changed.")

        return FrozenCSVFinalInputs(
            source_search_sha256=hashlib.sha256(
                encoded.encode("utf-8")
            ).hexdigest(),
            specification=deepcopy(specification),
            partition=DevelopmentTestSplit(
                X_development=prepared.X_development.copy(deep=True),
                X_test=prepared.X_test.copy(deep=True),
                y_development=prepared.y_development.copy(deep=True),
                y_test=prepared.y_test.copy(deep=True),
            ),
            numeric_columns=deepcopy(controls["numeric_columns"]),
            categorical_columns=deepcopy(controls["categorical_columns"]),
            expected_fingerprints={
                "development": deepcopy(
                    partition_settings["development_fingerprint"]
                ),
                "test": deepcopy(
                    partition_settings["reserved_test_fingerprint"]
                ),
            },
        )
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed CSV search report.") from exc


def _write_final_receipt(path, receipt):
    """Replace a receipt atomically without leaving partial JSON."""
    import os
    from tempfile import NamedTemporaryFile

    encoded = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".final-receipt-", delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            from pathlib import Path
            Path(temporary).unlink(missing_ok=True)


def run_csv_final_evaluation(
    path, search_report: dict, *, receipt_directory, timeout_seconds=60,
) -> dict:
    """Evaluate the frozen winner once per saved report and receipt directory."""
    from datetime import datetime, timezone
    from pathlib import Path
    from backend.evaluation.final_worker import evaluate_final_with_timeout

    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not isfinite(timeout_seconds) or timeout_seconds <= 0
    ):
        raise ValueError("Final timeout must be positive and finite.")
    if (
        not isinstance(receipt_directory, (str, Path))
        or not str(receipt_directory).strip()
    ):
        raise ValueError("A persistent final-evaluation receipt directory is required.")

    frozen = prepare_csv_final_inputs(path, search_report)
    directory = Path(receipt_directory)
    directory.mkdir(parents=True, exist_ok=True)
    receipt_path = directory / (frozen.source_search_sha256 + ".json")
    from backend.models.environment import current_model_environment
    receipt = {
        "environment": current_model_environment(),
        "implementation_sha256": classification_implementation(),
        "schema_version": "1.0",
        "mode": "csv_final_evaluation",
        "selection_metric": search_report.get("selection_metric", "f1_macro"),
        "selection_direction": "maximize",
        "status": "started",
        "source_search_sha256": frozen.source_search_sha256,
        "selected_pipeline": deepcopy(frozen.specification),
        "partition_fingerprints": deepcopy(frozen.expected_fingerprints),
        "numeric_columns": deepcopy(frozen.numeric_columns),
        "categorical_columns": deepcopy(frozen.categorical_columns),
        "timeout_seconds": timeout_seconds,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "max_final_fit_evaluations": 1,
        "actual_model_calls": 0,
        "promotion_allowed": False,
    }
    try:
        with receipt_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
            handle.flush()
            import os
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ValueError(
            "Final evaluation was already reserved for this saved search report."
        ) from exc

    try:
        report = evaluate_final_with_timeout(
            deepcopy(frozen.specification),
            frozen.partition,
            numeric_columns=deepcopy(frozen.numeric_columns),
            categorical_columns=deepcopy(frozen.categorical_columns),
            expected_fingerprints=deepcopy(frozen.expected_fingerprints),
            timeout_seconds=timeout_seconds,
        )
        json.dumps(report, allow_nan=False)
        if (
            not isinstance(report, dict)
            or report.get("development_rows") != len(frozen.partition.y_development)
            or report.get("test_rows") != len(frozen.partition.y_test)
            or type(report.get("converged")) is not bool
            or not isinstance(report.get("warnings"), list)
        ):
            raise ValueError("Final worker returned an invalid report.")
        metrics = report.get("test_metrics")
        if not isinstance(metrics, dict) or set(metrics) != {"accuracy", "f1_macro"}:
            raise ValueError("Final worker returned invalid test metrics.")
        for value in metrics.values():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value) or not 0 <= value <= 1
            ):
                raise ValueError("Final worker returned invalid test metrics.")

        receipt.update({
            "status": "completed",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "actual_final_fit_evaluations": 1,
            "report": deepcopy(report),
            "limitations": [
                "One held-out evaluation does not establish generalization.",
                "This receipt blocks repeats only for this report in this directory.",
                "Changing the report or receipt directory can bypass that scope.",
                "Test metrics must not guide subsequent tuning of this experiment.",
            ],
        })
        _write_final_receipt(receipt_path, receipt)
        return deepcopy(receipt)
    except Exception as exc:
        receipt.update({
            "status": "failed",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "error_type": type(exc).__name__,
        })
        try:
            _write_final_receipt(receipt_path, receipt)
        except Exception:
            pass
        raise


def _validate_csv_search_result(snapshot):
    """Verify grid membership and selection against recorded evaluations."""
    from backend.evolution.lineage import pipeline_id
    from backend.evolution.records import build_search_record
    from backend.evolution.search_space import (
        validate_classification_space_description,
    )

    result = snapshot["result"]
    space = validate_classification_space_description(snapshot["search_space"])
    allowed = {pipeline_id(item) for item in space["candidates"]}
    if pipeline_id(result["best_pipeline"]) not in allowed:
        raise ValueError("Selected winner is outside the declared grid.")

    if snapshot["strategy"] != "random":
        build_search_record(
            result,
            dataset_version_id=snapshot["data_provenance"]["source_sha256"],
            evaluation_protocol_id="csv_development_holdout",
            configuration={
                **deepcopy(snapshot["controls"]),
                "search_space": deepcopy(snapshot["search_space"]),
            },
        )
        return

    evaluations = result["evaluations"]
    if (
        not isinstance(evaluations, list)
        or len(evaluations) != result["total_evaluations"]
    ):
        raise ValueError("Random evaluation count is inconsistent.")
    identifiers = []
    eligible = []
    for entry in evaluations:
        identifier = pipeline_id(entry["pipeline"])
        if identifier not in allowed:
            raise ValueError("Recorded evaluation is outside the declared grid.")
        identifiers.append(identifier)
        if entry["status"] not in {"completed", "failed"}:
            raise ValueError("Unknown random evaluation status.")
        if entry["status"] == "completed":
            if type(entry["converged"]) is not bool:
                raise ValueError("Invalid evaluation convergence flag.")
            for name in ("accuracy", "f1_macro"):
                value = entry["metrics"][name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value) or not 0 <= value <= 1
                ):
                    raise ValueError("Invalid recorded development metric.")
            if entry["converged"]:
                eligible.append(deepcopy(entry))
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Random evaluations contain duplicate configurations.")
    eligible.sort(key=lambda entry: entry["metrics"][snapshot.get("selection_metric", "f1_macro")], reverse=True)
    if not eligible or result["ranked"] != eligible:
        raise ValueError("Random ranking does not match completed evaluations.")
    if (
        result["best_pipeline"] != eligible[0]["pipeline"]
        or result["best_metrics"] != eligible[0]["metrics"]
    ):
        raise ValueError("Random winner does not match evaluated ranking.")


def classification_implementation():
    """Training/parser identity recorded for newly evaluated CSV models."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    paths = ("backend/data/csv_preparation.py", "backend/ml/builder.py",
             "backend/ml/validation.py", "contracts/pipeline.v1.schema.json")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}
