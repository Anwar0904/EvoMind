from math import isfinite
import json
from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    """Raised when a local Ollama request fails."""


@dataclass(frozen=True)
class OllamaClient:
    model: str
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 60.0

    def generate(
        self,
        prompt: str,
        *,
        schema: dict | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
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
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            raise OllamaError("Could not get a response from Ollama.") from exc

        answer = result.get("response") if isinstance(result, dict) else None
        if not isinstance(answer, str):
            raise OllamaError("Ollama returned a response in an unexpected format.")
        return answer
