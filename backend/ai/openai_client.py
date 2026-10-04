"""OpenAI Responses adapter for EvoMind's LLMClient interface."""

from dataclasses import dataclass, field

from backend.ai.hosted_common import (
    HostedProviderError, check_answer, post_json, prepare_request,
)
from backend.ai.response_metadata import collect_response_metadata


@dataclass(frozen=True)
class OpenAIClient:
    model: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 60.0
    max_output_tokens: int = 1024

    _response_metadata: dict = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    @property
    def last_response_metadata(self):
        """Return an independent snapshot from the latest generation attempt."""
        from copy import deepcopy
        return deepcopy(self._response_metadata) if self._response_metadata else None

    def generate(
        self,
        prompt: str,
        *,
        schema: dict | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
        self._response_metadata.clear()
        prompt, checked_schema, timeout = prepare_request(
            self, prompt, schema, timeout_seconds,
        )
        result = post_json(
            "https://api.openai.com/v1/responses",
            {
                "model": self.model,
                "input": prompt,
                "max_output_tokens": self.max_output_tokens,
                "stream": False,
                "store": False,
            },
            {"Authorization": "Bearer " + self.api_key},
            timeout,
        )
        if isinstance(result, dict):
            self._response_metadata.update(
                collect_response_metadata('openai', result)
            )
        if result.get("status") != "completed" or result.get("error"):
            raise HostedProviderError("OpenAI response did not complete.")
        output = result.get("output")
        if not isinstance(output, list):
            raise HostedProviderError("OpenAI returned invalid output.")
        parts = []
        messages = 0
        for item in output:
            if not isinstance(item, dict):
                raise HostedProviderError("OpenAI returned invalid output.")
            if item.get("type") == "reasoning":
                continue
            if (
                item.get("type") != "message"
                or item.get("role") != "assistant"
                or item.get("status") != "completed"
                or not isinstance(item.get("content"), list)
            ):
                raise HostedProviderError("OpenAI returned unsupported output.")
            messages += 1
            for block in item["content"]:
                if (
                    not isinstance(block, dict)
                    or block.get("type") != "output_text"
                    or not isinstance(block.get("text"), str)
                ):
                    raise HostedProviderError(
                        "OpenAI response was refused or contained unsupported content."
                    )
                parts.append(block["text"])
        if messages != 1:
            raise HostedProviderError("OpenAI returned no single assistant message.")
        return check_answer("".join(parts), checked_schema)
