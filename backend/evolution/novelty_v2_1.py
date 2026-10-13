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
