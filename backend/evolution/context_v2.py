"""Aggregate development context and bounded memory of measured evaluations."""
import copy
import math
import re
from collections import Counter

import numpy as np

from backend.evolution.population_v2 import _checked
from backend.ml.data_validation import validate_classification_inputs, validate_feature_columns


PROFILE_POLICY = "development_aggregates_sample2000_features8_per_type_v1"
FEEDBACK_POLICY = "family_best_global_top3_failures2_recent3_max12_v1"


def development_profile(X, y, *, numeric_columns, categorical_columns):
    errors = validate_classification_inputs(X, y) + validate_feature_columns(
        X, numeric_columns=numeric_columns, categorical_columns=categorical_columns)
    if errors:
        raise ValueError("Invalid development context")
    indexes = np.linspace(0, len(X)-1, min(len(X), 2000), dtype=int)
    sample = X.iloc[indexes]
    counts = sorted(int(n) for n in y.value_counts().tolist())
    details = []
    for kind, columns in (("numeric", numeric_columns), ("categorical", categorical_columns)):
        for index, name in enumerate(columns[:8]):
            values = sample[name].dropna()
            item = dict(feature_id=kind + "_" + str(index), kind=kind,
                        sample_missing_fraction=float(sample[name].isna().mean()),
                        sample_unique_count=int(values.nunique()))
            if kind == "numeric":
                numbers = values.to_numpy(dtype=float)
                item["sample_quantiles_05_50_95"] = (
                    [float(v) for v in np.quantile(numbers, [.05, .5, .95], method="nearest")]
                    if len(numbers) else [])
                largest = float(np.max(np.abs(numbers))) if len(numbers) else 0
                item["sample_magnitude_order"] = math.floor(math.log10(largest)) if largest else None
            details.append(item)
    return dict(policy=PROFILE_POLICY, scope="development", rows=len(X),
                numeric_features=len(numeric_columns), categorical_features=len(categorical_columns),
                classes=len(counts), class_counts=counts[:20], class_counts_omitted=max(0, len(counts)-20),
                minority_fraction=min(counts)/len(y), majority_fraction=max(counts)/len(y),
                sample_rows=len(sample), feature_details=details,
                feature_details_omitted=max(0, len(numeric_columns)-8)+max(0, len(categorical_columns)-8))


def measured_memory(records, grid):
    ranked = _checked(records, grid)
    for record in records:
        scores = record["fold_scores"]
        if not isinstance(scores, list) or any(type(v) not in (int, float) or
                not math.isfinite(v) or not 0 <= v <= 1 for v in scores):
            raise ValueError("Invalid fold feedback")
        if (type(record["converged"]) is not bool or not isinstance(record["errors"], list) or
                any(not isinstance(v, str) for v in record["errors"]) or
                (record["mean_f1"] is not None and not scores)):
            raise ValueError("Invalid measured feedback")
    family_best = {}
    for record in ranked:
        family_best.setdefault(record["pipeline"]["model"], record)
    failures = [r for r in records if r["mean_f1"] is None]
    priority = [family_best[k] for k in sorted(family_best)] + ranked[:3] + failures[-2:] + records[-3:]
    selected, seen = [], set()
    for record in priority:
        ident = record["candidate_id"]
        if ident in seen or len(selected) >= 12:
            continue
        seen.add(ident)
        errors = Counter(v if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", v)
                         else "OtherFailure" for v in record["errors"])
        names = sorted(errors)[:8]
        state = ("eligible" if record["mean_f1"] is not None else "failed" if record["errors"]
                 else "nonconverged" if not record["converged"] else "incomplete")
        selected.append(dict(candidate_id=ident, pipeline=copy.deepcopy(record["pipeline"]),
            mean_f1=record["mean_f1"], fold_scores=list(record["fold_scores"][:8]),
            fold_scores_omitted=max(0, len(record["fold_scores"])-8), converged=record["converged"],
            state=state, errors=names, error_counts={name: errors[name] for name in names},
            errors_omitted=sum(errors.values())-sum(errors[name] for name in names)))
    return selected
