from typing import Protocol


class LLMClient(Protocol):
    """Common interface for models that generate text proposals."""

    def generate(
        self,
        prompt: str,
        *,
        schema: dict | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
        """Return the model's response to a prompt."""
        ...
