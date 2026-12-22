"""Runtime factory for selecting Groq, Gemini, or Ollama LLM clients."""

from __future__ import annotations

from typing import Literal

from talent_pro.llm.base import LLMClient, LLMClientError, clean_env_value

ProviderName = Literal["groq", "gemini", "ollama"]
DEFAULT_PROVIDER: ProviderName = "groq"


def is_ollama_disabled() -> bool:
    """Return True when local-only Ollama is disabled for demo deployments."""
    for env_name in ("DISABLE_OLLAMA", "DEMO_READONLY"):
        val = (clean_env_value(env_name) or "").lower()
        if val in {"1", "true", "yes"}:
            return True
    return False


def create_llm_client(
    provider: str | None = None,
    *,
    model: str | None = None,
    api_key: str | None = None,
    host: str | None = None,
) -> LLMClient:
    """Instantiate the requested LLM adapter using lazy SDK imports."""
    selected = (
        (provider or "").strip().lower()
        or (clean_env_value("LLM_PROVIDER") or DEFAULT_PROVIDER).lower()
    )

    if selected == "groq":
        from talent_pro.llm.groq_client import GroqClient

        return GroqClient(api_key=api_key, model=model)
    if selected == "gemini":
        from talent_pro.llm.gemini_client import GeminiClient

        return GeminiClient(api_key=api_key, model=model)
    if selected == "ollama":
        if is_ollama_disabled():
            raise LLMClientError(
                "Ollama provider is disabled in demo mode (available in local mode only)."
            )
        from talent_pro.llm.ollama_client import OllamaClient

        return OllamaClient(model=model, host=host)

    raise LLMClientError(
        f"Unsupported LLM provider '{selected}'. Expected one of: groq, gemini, ollama."
    )


__all__ = ["DEFAULT_PROVIDER", "ProviderName", "create_llm_client", "is_ollama_disabled"]