from copy import deepcopy
import json

from backend.evolution.lineage import pipeline_id
from backend.evolution.llm_scheduling import plan_feedback_guidance


def validate_guidance_history(configuration: dict, result: dict) -> None:
    """Check recorded scheduling decisions against prior development evidence."""
    policy = result.get("llm_scheduling", "legacy")
    declared = configuration.get("llm_scheduling", "legacy")
    if (
        not isinstance(policy, str)
        or policy not in {"legacy", "after_measured_feedback"}
        or policy != declared
    ):
        raise ValueError("Recorded LLM scheduling policy differs from configuration.")
    history = result["history"]
    if policy == "legacy":
        if any("guidance_schedule" in generation for generation in history):
            raise ValueError("Legacy history contains measured-feedback schedules.")
        return

    measured = set()
    failed = set()
    previous_total = 0
    initial_cap = None
    generation_limit = None
    try:
        for index, generation in enumerate(history):
            schedule = generation["guidance_schedule"]
            inputs = deepcopy(schedule["inputs"])
            if index == 0:
                initial_cap = inputs["remaining_evaluations"]
                generation_limit = inputs["max_generations"]
                if (
                    "max_evaluations" in configuration
                    and configuration["max_evaluations"] != initial_cap
                ):
                    raise ValueError("Recorded scheduling fit cap differs.")
                if (
                    "max_generations" in configuration
                    and configuration["max_generations"] != generation_limit
                ):
                    raise ValueError("Recorded scheduling generation cap differs.")

            expected_inputs = {
                "generation": generation["generation"],
                "max_generations": generation_limit,
                "measured_count": len(measured),
                "parent_count": len(generation["parents"]),
                "remaining_evaluations": (
                    None if initial_cap is None else initial_cap - previous_total
                ),
                "remaining_calls": inputs["remaining_calls"],
            }
            if json.dumps(inputs, sort_keys=True, allow_nan=False) != json.dumps(
                expected_inputs, sort_keys=True, allow_nan=False
            ):
                raise ValueError("Scheduling inputs differ from prior history.")

            expected = plan_feedback_guidance(**expected_inputs)
            attempts = generation["llm_attempts"]
            if not expected["request_proposals"] and attempts:
                raise ValueError("An unscheduled generation contains LLM attempts.")
            if len(attempts) > expected["max_proposals"]:
                raise ValueError("LLM attempt count exceeds its scheduled limit.")

            known = measured | failed
            admitted = any(
                attempt["status"] == "proposed"
                and "pipeline" in attempt
                and pipeline_id(attempt["pipeline"]) not in known
                for attempt in attempts
            )
            if not admitted:
                expected["reserved_descendant_evaluations"] = 0
                expected["evaluation_cap"] = expected_inputs["remaining_evaluations"]
            if json.dumps(schedule, sort_keys=True, allow_nan=False) != json.dumps(
                expected, sort_keys=True, allow_nan=False
            ):
                raise ValueError("Recorded guidance schedule is inconsistent.")
            cap = expected["evaluation_cap"]
            if cap is not None and generation["new_evaluations"] > cap:
                raise ValueError("Generation exceeded its scheduled fit allowance.")

            measured.update(
                pipeline_id(entry["pipeline"])
                for entry in generation["population"]["ranked"]
            )
            failed.update(
                pipeline_id(entry["pipeline"])
                for entry in generation["population"]["failures"]
            )
            previous_total = generation["total_evaluations"]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Malformed guidance scheduling history.") from exc
