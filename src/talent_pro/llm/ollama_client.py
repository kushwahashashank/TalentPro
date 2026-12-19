"""Local Ollama adapter implementing LLMClient."""

from __future__ import annotations

from typing import Any

import ollama

from talent_pro.llm.base import LLMClientError, clean_env_value

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"


class OllamaClient:
    """Calls a local Ollama server for structured JSON or free-text responses."""

    provider = "ollama"

    def __init__(
        self,
        *,
        model: str | None = None,
        host: str | None = None,
    ) -> None:
        self.model = (
            (model or "").strip()
            or clean_env_value("OLLAMA_MODEL")
            or DEFAULT_OLLAMA_MODEL
        )
        self.host = (
            (host or "").strip()
            or clean_env_value("OLLAMA_BASE_URL")
            or DEFAULT_OLLAMA_BASE_URL
        )
        self._client = ollama.Client(host=self.host)

    def _chat(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        json_mode: bool,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": {"temperature": temperature},
        }
        if json_mode:
            request_kwargs["format"] = "json"

        response = self._client.chat(**request_kwargs)
        if isinstance(response, dict):
            content = response.get("message", {}).get("content")
        else:
            message = getattr(response, "message", None)
            content = getattr(message, "content", None)

        if not content:
            raise LLMClientError("Ollama returned an empty response.")
        return content

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any] | str:
        return self._chat(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=True,
        )

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        return self._chat(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=False,
        )


__all__ = ["DEFAULT_OLLAMA_BASE_URL", "DEFAULT_OLLAMA_MODEL", "OllamaClient"]