"""Score-free, complete novelty context for both proposal arms."""
import copy
import hashlib
import json


POLICY = "all_evaluated_configurations_without_scores_v1"
INSTRUCTION = (
    "Propose one configuration from allowed_space to improve macro F1. "
    "Every pipeline in excluded_configurations has already been evaluated; "
    "do not return any of them unchanged. Feedback, when present, describes "
    "past evaluations, not new candidates. Change at least one allowed "
    "setting and check the entire configuration against the exclusions. "
    "Return only the pipeline object required by the response schema."
)


def proposal_novelty(grid, known):
    def ident(spec):
        raw = json.dumps(
            spec, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(raw.encode()).hexdigest()
    by_id = {ident(spec): spec for spec in grid}
    if len(by_id) != len(grid) or not set(known) <= set(by_id):
        raise ValueError("Invalid novelty grid or unknown evaluated candidate")
    return dict(
        novelty_policy=POLICY,
        instruction=INSTRUCTION,
        excluded_configurations=[
            copy.deepcopy(by_id[key]) for key in sorted(set(known))
        ],
    )


def proposal_response_schema(grid, known):
    """Describe exactly the unseen finite grid using disjoint positive branches.

    Merge values only when their remaining allowed combinations are identical.
    This preserves correlations between fields without negative schema keywords.
    """
    encode = lambda value: json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    ident = lambda spec: hashlib.sha256(encode(spec).encode()).hexdigest()
    fields = ("model", "parameters", "scaler", "imputer", "features")
    by_id = {ident(spec): spec for spec in grid}
    known = set(known)
    if len(by_id) != len(grid) or not known <= set(by_id):
        raise ValueError("Invalid novelty grid or unknown evaluated candidate")
    if any(set(spec) != set(fields) for spec in grid):
        raise ValueError("Invalid pipeline fields")
    rows = [by_id[key] for key in sorted(set(by_id) - known)]
    if not rows:
        raise ValueError("No unseen configurations remain")

    def boxes(rows, depth):
        if depth == len(fields):
            return [{}]
        field = fields[depth]
        groups = {}
        for row in rows:
            groups.setdefault(encode(row[field]), []).append(row)
        merged = {}
        for value in sorted(groups):
            for suffix in boxes(groups[value], depth + 1):
                entry = merged.setdefault(encode(suffix), [suffix, []])
                entry[1].append(copy.deepcopy(groups[value][0][field]))
        return [dict(suffix, **{field: {"enum": values}})
                for suffix, values in merged.values()]

    return {"oneOf": [dict(type="object", properties=properties,
                          required=list(fields), additionalProperties=False)
                      for properties in boxes(rows, 0)]}
