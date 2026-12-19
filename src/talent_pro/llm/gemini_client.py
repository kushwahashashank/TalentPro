"""Google Gemini adapter implementing LLMClient via google-genai."""

from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from talent_pro.llm.base import LLMClientError, clean_env_value

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class GeminiClient:
    """Calls Google Gemini models for structured JSON or free-text responses."""

    provider = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        resolved_key = (api_key or "").strip() or clean_env_value(
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        )
        if not resolved_key:
            raise LLMClientError(
                "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) for GeminiClient."
            )

        self.model = (
            (model or "").strip()
            or clean_env_value("GEMINI_MODEL", "GOOGLE_MODEL")
            or DEFAULT_GEMINI_MODEL
        )
        self._client = genai.Client(api_key=resolved_key)

    def _generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        json_mode: bool,
    ) -> str:
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        text = getattr(response, "text", None)
        if not text:
            raise LLMClientError("Gemini returned an empty response.")
        return text

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any] | str:
        return self._generate(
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
        return self._generate(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=False,
        )


__all__ = ["DEFAULT_GEMINI_MODEL", "GeminiClient"]