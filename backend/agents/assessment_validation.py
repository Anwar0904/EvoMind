import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "data-scientist-assessment.v1.schema.json"
)


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_dataset_assessment(report: dict) -> None:
    """Check report structure and internal decision consistency."""
    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Assessment must contain finite JSON values.") from exc

    error = next(_validator().iter_errors(report), None)
    if error is not None:
        raise ValueError(f"Invalid assessment structure: {error.message}")

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(message)

    try:
        profile = report["profile"]
        target = profile["target"]
        risks = profile["risks"]
        recommendations = report["feature_recommendations"]
        split = report["split_check"]
        blockers = report["blockers"]

        require(
            type(target["row_count"]) is int
            and target["row_count"] == profile["row_count"],
            "Target and feature row counts differ.",
        )
        require(
            isinstance(risks["findings"], list)
            and type(risks["finding_count"]) is int
            and risks["finding_count"] == len(risks["findings"]),
            "Risk finding count is inconsistent.",
        )
        require(
            type(risks["review_required"]) is bool
            and risks["review_required"] == bool(risks["findings"])
            and risks["leakage_assessment"] == "not_certified",
            "Risk review state is inconsistent.",
        )

        expected_status = (
            "blocked" if blockers
            else "review_required" if risks["review_required"]
            else "eligible_for_search"
        )
        require(
            report["status"] == expected_status
            and report["technical_checks_passed"] == (not blockers),
            "Assessment status contradicts its blockers or risks.",
        )

        columns = profile["columns"]
        require(isinstance(columns, list), "Profile columns must be a list.")
        names = [column["name"] for column in columns]
        require(
            all(isinstance(name, str) and name for name in names)
            and len(names) == len(set(names)) == profile["column_count"],
            "Profile column identities or count are inconsistent.",
        )

        numeric = recommendations["numeric_columns"]
        categorical = recommendations["categorical_columns"]
        selected = numeric + categorical
        excluded = [
            item["name"] for item in recommendations["excluded_columns"]
        ]
        require(
            len(selected + excluded) == len(set(selected + excluded))
            and set(selected + excluded) == set(names),
            "Feature selections and exclusions must partition profile columns.",
        )
        require(
            set(numeric).issubset(profile["schema"]["numeric_columns"])
            and set(categorical).issubset(
                profile["schema"]["categorical_columns"]
            ),
            "Recommended feature types contradict the profile schema.",
        )
        require(
            recommendations["ready_for_feature_validation"]
            == (not recommendations["validation_errors"])
            and bool(selected)
            == recommendations["ready_for_feature_validation"],
            "Feature recommendation readiness is inconsistent.",
        )

        if split["feasible"]:
            require(
                split["training_rows"] is not None
                and split["validation_rows"] is not None
                and split["training_rows"] + split["validation_rows"]
                == profile["row_count"]
                and split["error"] is None,
                "Successful split counts or error state are inconsistent.",
            )
        else:
            require(
                split["training_rows"] is None
                and split["validation_rows"] is None
                and bool(split["error"])
                and not split["training_feature_errors"],
                "Failed split state is inconsistent.",
            )

        blocker_rules = {item["rule"] for item in blockers}
        require(
            split["feasible"]
            or "holdout_split_failed" in blocker_rules,
            "A failed split requires a blocker.",
        )
        require(
            not split["training_feature_errors"]
            or "training_features_invalid" in blocker_rules,
            "Invalid training features require a blocker.",
        )
        require(
            not recommendations["validation_errors"]
            or "no_valid_feature_selection" in blocker_rules,
            "An invalid feature selection requires a blocker.",
        )
        require(
            not any(
                finding["rule"] == "exact_target_copy"
                for finding in risks["findings"]
            )
            or "exact_target_copy" in blocker_rules,
            "An exact target copy requires a blocker.",
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Assessment contains malformed profile sections.") from exc
