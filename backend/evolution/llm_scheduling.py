def plan_feedback_guidance(
    *,
    generation: int,
    max_generations: int,
    measured_count: int,
    parent_count: int,
    remaining_evaluations: int | None,
    remaining_calls: int | None = None,
) -> dict:
    """Plan measured-feedback proposals within the available fit budget."""
    for name, value, minimum in (
        ("generation", generation, 1),
        ("max_generations", max_generations, 1),
        ("measured_count", measured_count, 0),
        ("parent_count", parent_count, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if generation > max_generations:
        raise ValueError("Generation exceeds the configured limit.")
    for name, value in (
        ("remaining_evaluations", remaining_evaluations),
        ("remaining_calls", remaining_calls),
    ):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be a non-negative integer or None.")

    plan = {
        "policy": "after_measured_feedback",
        "inputs": {
            "generation": generation,
            "max_generations": max_generations,
            "measured_count": measured_count,
            "parent_count": parent_count,
            "remaining_evaluations": remaining_evaluations,
            "remaining_calls": remaining_calls,
        },
        "request_proposals": False,
        "max_proposals": 0,
        "evaluation_cap": remaining_evaluations,
        "reserved_descendant_evaluations": 0,
        "reason": None,
    }
    if measured_count == 0:
        plan["reason"] = "waiting_for_measured_feedback"
        return plan
    if remaining_calls == 0:
        plan["reason"] = "call_budget_exhausted"
        return plan
    if remaining_evaluations == 0:
        plan["reason"] = "fit_budget_exhausted"
        return plan

    reserve = 0
    if remaining_evaluations is not None and generation < max_generations:
        if remaining_evaluations < 2:
            plan["reason"] = "insufficient_budget_for_proposal_and_descendant"
            return plan
        reserve = 1

    proposal_limit = parent_count
    if remaining_calls is not None:
        proposal_limit = min(proposal_limit, remaining_calls)
    evaluation_cap = (
        None if remaining_evaluations is None
        else remaining_evaluations - reserve
    )
    if evaluation_cap is not None:
        proposal_limit = min(proposal_limit, evaluation_cap)
    plan.update({
        "request_proposals": True,
        "max_proposals": proposal_limit,
        "evaluation_cap": evaluation_cap,
        "reserved_descendant_evaluations": reserve,
        "reason": "measured_feedback_available",
    })
    return plan
