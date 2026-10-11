"""Six research arms; only pipeline guidance may use this LLM gateway."""
import hashlib
import time

from backend.evolution.discovery_v2_1 import digest, run


VARIANTS = {
    "evolution": ("evolution", False),
    "random_selection": ("random", False),
    "pool_without_feedback": ("pool", False),
    "pool_with_feedback": ("pool", True),
    "proposal_without_feedback": ("proposal", False),
    "proposal_with_feedback": ("proposal", True),
}


class ResearchLLMGateway:
    ROLE = "pipeline_guidance"

    def __init__(self, client, max_calls):
        if not callable(getattr(client, "generate", None)):
            raise ValueError("A provider client is required")
        if type(max_calls) is not int or max_calls < 0:
            raise ValueError("Invalid call cap")
        self._client = client
        self._cap = max_calls
        self.audit = []

    def generate_for(self, role, prompt, **kwargs):
        if role != self.ROLE:
            raise ValueError("Other LLM roles are disabled in this experiment")
        if len(self.audit) >= self._cap:
            raise ValueError("Research call cap exhausted")
        entry = dict(role=role, call_number=len(self.audit) + 1,
                     prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                     status="started")
        self.audit.append(entry)  # count the attempt before calling the provider
        started = time.monotonic()
        try:
            response = self._client.generate(prompt, **kwargs)
            entry["status"] = "returned"
            return response
        except Exception as error:
            entry.update(status="provider_error", error_type=type(error).__name__)
            raise
        finally:
            entry["elapsed_seconds"] = time.monotonic() - started

    def generate(self, prompt, **kwargs):
        return self.generate_for(self.ROLE, prompt, **kwargs)


def run_variant(X, y, *, variant, client=None, **controls):
    """Direct search entry point; does not invoke the product agent workflow."""
    if variant not in VARIANTS:
        raise ValueError("Unknown research variant")
    if {"mode", "measured_feedback"} & set(controls):
        raise ValueError("The variant fixes mode and feedback; overrides are forbidden")
    mode, feedback = VARIANTS[variant]
    guided = mode in {"pool", "proposal"}
    if not guided and client is not None:
        raise ValueError("Non-LLM variants must not receive a provider client")
    gateway = ResearchLLMGateway(client, controls.get("max_calls", 2)) if guided else None
    result = run(X, y, mode=mode, measured_feedback=feedback,
                 client=gateway, **controls)
    audit = gateway.audit if gateway else []
    if result["actual_calls"] != len(audit):
        raise ValueError("Provider-call accounting mismatch")
    result.pop("result_sha256")
    result.update(research_variant=variant,
                  allowed_llm_roles=["pipeline_guidance"] if guided else [],
                  llm_call_audit=audit,
                  isolation_scope="Direct v2.1 runner and its gateway; not a global provider firewall")
    result["result_sha256"] = digest(result)
    from backend.evaluation.result_validation_v2_1 import validate_result
    validate_result(result, X, y, variant=variant, controls=controls)
    return result
