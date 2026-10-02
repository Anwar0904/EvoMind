from __future__ import annotations

import pandas as pd

from backend.data.profiling.target import analyze_class_distribution
from backend.data.quality.checks import analyze_quality
from backend.data.schema.detector import detect_schema


def analyze_classification_risks(
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:
    """Report development-data review signals without changing features."""
    target = analyze_class_distribution(X, y)
    schema = detect_schema(X)
    quality = analyze_quality(X)
    findings = []

    def add(rule: str, columns: list[str], evidence: dict, message: str) -> None:
        findings.append({
            "rule": rule,
            "columns": columns,
            "evidence": evidence,
            "message": message,
        })

    comparable = (
        schema["numeric_columns"]
        + schema["categorical_columns"]
        + schema["boolean_columns"]
    )
    for name in X.columns:
        if name not in comparable:
            continue

        values = X[name]
        if (
            not values.isna().any()
            and values.astype(object).eq(y.astype(object)).all()
        ):
            add(
                "exact_target_copy",
                [name],
                {"matching_rows": len(X), "row_count": len(X)},
                "Feature values equal the target on every development row. "
                "Review their origin before allowing this feature.",
            )

        if name in schema["categorical_columns"]:
            observed_count = int(values.notna().sum())
            unique_count = int(values.nunique(dropna=True))
            if observed_count >= 2 and unique_count == observed_count:
                add(
                    "unique_text_values",
                    [name],
                    {
                        "observed_count": observed_count,
                        "unique_observed_count": unique_count,
                    },
                    "Every observed text value is unique. Review whether this "
                    "is an identifier or a feature needing another encoding.",
                )

    if quality["duplicate_rows"]:
        add(
            "repeated_feature_rows",
            [],
            {"extra_duplicate_rows": quality["duplicate_rows"]},
            "Repeated feature rows exist. Review source records and grouping "
            "before assuming rows are independent.",
        )

    if target["smallest_class_count"] < 2:
        add(
            "insufficient_class_rows",
            [],
            {"smallest_class_count": target["smallest_class_count"]},
            "At least one class cannot appear in both partitions of a "
            "stratified holdout. Review the evaluation protocol.",
        )

    if schema["datetime_columns"]:
        add(
            "datetime_split_review",
            list(schema["datetime_columns"]),
            {"datetime_column_count": len(schema["datetime_columns"])},
            "Datetime columns exist. Determine whether deployment requires "
            "a chronological split before using a random holdout.",
        )

    return {
        "findings": findings,
        "finding_count": len(findings),
        "review_required": bool(findings),
        "leakage_assessment": "not_certified",
    }
