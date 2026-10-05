"""Anthropic Messages adapter for EvoMind's LLMClient interface."""

from dataclasses import dataclass, field

from backend.ai.hosted_common import (
    HostedProviderError, check_answer, post_json, prepare_request,
)
from backend.ai.response_metadata import collect_response_metadata


@dataclass(frozen=True)
class AnthropicClient:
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
            "https://api.anthropic.com/v1/messages",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_output_tokens,
                "stream": False,
            },
            {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            timeout,
        )
        if isinstance(result, dict):
            self._response_metadata.update(
                collect_response_metadata('anthropic', result)
            )
        if (
            result.get("type") != "message"
            or result.get("role") != "assistant"
            or result.get("stop_reason") != "end_turn"
            or not isinstance(result.get("content"), list)
        ):
            raise HostedProviderError(
                "Anthropic response did not finish with usable text."
            )
        parts = []
        for block in result["content"]:
            if (
                not isinstance(block, dict)
                or block.get("type") != "text"
                or not isinstance(block.get("text"), str)
            ):
                raise HostedProviderError(
                    "Anthropic returned unsupported response content."
                )
            parts.append(block["text"])
        return check_answer("".join(parts), checked_schema)
