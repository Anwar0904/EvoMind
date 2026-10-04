from math import isfinite
import json
from dataclasses import dataclass, field
from urllib.error import URLError
from urllib.request import Request, urlopen
from backend.ai.response_metadata import collect_response_metadata


class OllamaError(RuntimeError):
    """Raised when a local Ollama request fails."""


@dataclass(frozen=True)
class OllamaClient:
    model: str
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 60.0
    generation_options: dict | None = None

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
        if not self.model.strip():
            raise ValueError("Ollama model name cannot be empty.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        limits = [self.timeout_seconds]
        if timeout_seconds is not None:
            limits.append(timeout_seconds)
        for limit in limits:
            if (
                isinstance(limit, bool)
                or not isinstance(limit, (int, float))
                or not isfinite(limit)
                or limit <= 0
            ):
                raise ValueError("Timeout must be a positive finite number.")
        effective_timeout = min(limits)

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        options = _validated_generation_options(self.generation_options)
        if options is not None:
            payload["options"] = options
        if schema is not None:
            payload["format"] = schema
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url.rstrip('/')}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=effective_timeout) as response:
                result = json.load(response)
                if isinstance(result, dict):
                    self._response_metadata.update(
                        collect_response_metadata('ollama', result)
                    )
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            raise OllamaError("Could not get a response from Ollama.") from exc

        answer = result.get("response") if isinstance(result, dict) else None
        if not isinstance(answer, str):
            raise OllamaError("Ollama returned a response in an unexpected format.")
        return answer


def _validated_generation_options(options: dict | None) -> dict | None:
    """Validate EvoMind's bounded subset of Ollama generation options."""
    from copy import deepcopy

    if options is None:
        return None
    if not isinstance(options, dict):
        raise ValueError("Generation options must be a dictionary.")
    allowed = {"temperature", "seed", "num_predict", "num_ctx"}
    if set(options) - allowed:
        raise ValueError("Unsupported generation option.")
    if "temperature" in options:
        value = options["temperature"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or not 0 <= value <= 2
        ):
            raise ValueError("Temperature must be finite and between 0 and 2.")
    ranges = {
        "seed": (0, 2**32 - 1),
        "num_predict": (1, 8192),
        "num_ctx": (256, 32768),
    }
    for name, (minimum, maximum) in ranges.items():
        if name in options:
            value = options[name]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} is outside EvoMind's permitted range.")
    return deepcopy(options)


def describe_ollama_configuration(client: OllamaClient) -> dict:
    """Describe requested settings without making a provider request."""
    if not isinstance(client, OllamaClient):
        raise ValueError("Expected an OllamaClient.")
    if not isinstance(client.model, str) or not client.model.strip():
        raise ValueError("A model name is required.")
    timeout = client.timeout_seconds
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Timeout must be positive and finite.")
    options = _validated_generation_options(client.generation_options)
    return {
        "provider": "ollama",
        "model_requested": client.model,
        "timeout_seconds": timeout,
        "generation_options_requested": options,
        "unspecified_options": "provider_or_model_defaults",
        "stream": False,
    }
