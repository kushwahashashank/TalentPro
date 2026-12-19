"""Shared LLM client contracts for structured JSON and text generation."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class LLMClientError(Exception):
    """Raised when an LLM adapter is misconfigured or returns an empty response."""


@runtime_checkable
class JsonLLMClient(Protocol):
    """Contract satisfied by adapters supporting structured JSON generation."""

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any] | str:
        ...


@runtime_checkable
class TextLLMClient(Protocol):
    """Contract satisfied by adapters supporting free-text answer generation."""

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        ...


@runtime_checkable
class LLMClient(JsonLLMClient, TextLLMClient, Protocol):
    """Full adapter contract used across ingestion, JD parsing, and answer generation."""


def clean_env_value(*names: str) -> str | None:
    """Return the first non-empty stripped environment variable from names."""
    import os

    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


__all__ = [
    "JsonLLMClient",
    "LLMClient",
    "LLMClientError",
    "TextLLMClient",
    "clean_env_value",
]