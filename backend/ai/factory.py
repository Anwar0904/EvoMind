"""Select an LLM provider without issuing network requests."""

import os
from collections.abc import Mapping

from backend.ai.ollama import OllamaClient, describe_ollama_configuration
from backend.ai.openai_client import OpenAIClient
from backend.ai.anthropic_client import AnthropicClient
from backend.ai.hosted_common import prepare_request


def create_llm_client(
    provider: str,
    model: str,
    *,
    timeout_seconds: float = 60.0,
    max_output_tokens: int | None = None,
    generation_options: dict | None = None,
    credentials: Mapping[str, str] | None = None,
):
    """Build and validate a client; never generate text during construction."""
    if provider == "ollama":
        if max_output_tokens is not None:
            raise ValueError(
                "For Ollama, set num_predict through generation_options."
            )
        client = OllamaClient(
            model=model,
            timeout_seconds=timeout_seconds,
            generation_options=generation_options,
        )
        describe_ollama_configuration(client)
        return client

    providers = {
        "openai": (OpenAIClient, "OPENAI_API_KEY"),
        "anthropic": (AnthropicClient, "ANTHROPIC_API_KEY"),
    }
    if not isinstance(provider, str) or provider not in providers:
        raise ValueError("Unknown LLM provider.")
    if generation_options is not None:
        raise ValueError(
            "Ollama generation_options cannot be applied to hosted providers."
        )
    environment = os.environ if credentials is None else credentials
    if not isinstance(environment, Mapping):
        raise ValueError("Credentials must be an environment-style mapping.")
    client_type, key_name = providers[provider]
    api_key = environment.get(key_name)
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError(f"Missing credential: {key_name}.")
    client = client_type(
        model=model,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        max_output_tokens=(
            1024 if max_output_tokens is None else max_output_tokens
        ),
    )
    prepare_request(client, "Validate client configuration", None, None)
    return client


def validate_provider_arguments(args):
    """Validate CLI controls without accessing credentials."""
    from math import isfinite

    if args.provider not in ("ollama", "openai", "anthropic"):
        raise ValueError("Unknown LLM provider.")
    if args.model is None:
        if args.provider != "ollama":
            raise ValueError("Hosted providers require an explicit --model.")
        args.model = "qwen2.5:3b"
    if not isinstance(args.model, str) or not args.model.strip():
        raise ValueError("A model name is required.")
    if (
        isinstance(args.timeout, bool)
        or not isinstance(args.timeout, (int, float))
        or not isfinite(args.timeout)
        or args.timeout <= 0
    ):
        raise ValueError("Timeout must be positive and finite.")
    if args.provider == "ollama":
        if args.max_output_tokens is not None:
            raise ValueError("Use generation-options num_predict for Ollama.")
    else:
        if args.generation_options is not None:
            raise ValueError("generation-options applies only to Ollama.")
        if args.max_output_tokens is None:
            args.max_output_tokens = 1024
        if (
            type(args.max_output_tokens) is not int
            or not 1 <= args.max_output_tokens <= 8192
        ):
            raise ValueError("Output token limit must be between 1 and 8192.")
