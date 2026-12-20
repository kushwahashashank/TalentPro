"""Groq adapter implementing LLMClient via the native groq SDK."""

from __future__ import annotations

from typing import Any

from groq import Groq

from talent_pro.llm.base import LLMClientError, clean_env_value

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_JSON_MAX_COMPLETION_TOKENS = 2048
DEFAULT_REASONING_EFFORT = "low"


def _is_gpt_oss_model(model: str) -> bool:
    return model.lower().startswith("openai/gpt-oss-")


def _is_retryable_json_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "json_validate_failed" in text or "empty response" in text


class GroqClient:
    """Calls Groq chat completions for structured JSON or free-text responses."""

    provider = "groq"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        resolved_key = (api_key or "").strip() or clean_env_value("GROQ_API_KEY")
        if not resolved_key:
            raise LLMClientError("Missing GROQ_API_KEY for GroqClient.")

        self.model = (
            (model or "").strip()
            or clean_env_value("GROQ_MODEL")
            or DEFAULT_GROQ_MODEL
        )
        env_max = clean_env_value("GROQ_MAX_COMPLETION_TOKENS")
        self._max_completion_tokens = (
            max_completion_tokens
            if max_completion_tokens is not None
            else (int(env_max) if env_max and env_max.isdigit() else DEFAULT_JSON_MAX_COMPLETION_TOKENS)
        )
        env_effort = clean_env_value("GROQ_REASONING_EFFORT")
        self._reasoning_effort = (
            (reasoning_effort or "").strip()
            or (env_effort.strip() if env_effort else "")
            or DEFAULT_REASONING_EFFORT
        )
        self._client = Groq(api_key=resolved_key)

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

        user_content = prompt
        if json_mode:
            # Groq JSON object mode expects the word "json" in at least one message.
            combined = f"{system_prompt or ''}\n{prompt}".lower()
            if "json" not in combined:
                user_content = f"{prompt}\n\nReturn valid JSON."

        messages.append({"role": "user", "content": user_content})

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": self._max_completion_tokens,
        }
        if _is_gpt_oss_model(self.model):
            request_kwargs["reasoning_effort"] = self._reasoning_effort
            request_kwargs["include_reasoning"] = False
        if json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}

        attempts = 2 if json_mode else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                response = self._client.chat.completions.create(**request_kwargs)
                content = response.choices[0].message.content if response.choices else None
                if not content:
                    raise LLMClientError("Groq returned an empty response.")
                return content
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < attempts and _is_retryable_json_error(exc):
                    # Give the retry slightly more completion headroom if it truncated.
                    if json_mode:
                        request_kwargs["max_completion_tokens"] = min(
                            max(self._max_completion_tokens * 2, 3072), 4096
                        )
                    continue
                raise

        raise last_exc or LLMClientError("Groq request failed.")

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


__all__ = ["DEFAULT_GROQ_MODEL", "GroqClient"]