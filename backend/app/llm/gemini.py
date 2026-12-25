"""Google Gemini LLM client using the official Google Gen AI Python SDK."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import get_settings
from app.llm.base import BaseLLM, LLMConfigurationError, LLMError
from app.llm.prompts import GROUNDED_QA_SYSTEM_PROMPT, build_qa_user_prompt
from app.retrieval.dense import RetrievedPassage


class GeminiLLM(BaseLLM):
    """Grounded answer generator backed by Google's Gemini API."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        temperature: float = 0.2,
        *,
        client_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        settings = get_settings()

        raw_key = api_key if api_key is not None else (
            settings.gemini_api_key or os.environ.get("GOOGLE_API_KEY")
        )
        self._api_key = raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else None

        resolved_model = settings.gemini_model_name if model_name is None else model_name
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ValueError("model_name must be a non-empty string.")
        self.model_name = resolved_model.strip()

        resolved_timeout = (
            settings.gemini_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        if isinstance(resolved_timeout, bool) or not isinstance(resolved_timeout, (int, float)) or resolved_timeout <= 0:
            raise ValueError(
                f"timeout_seconds must be a positive number, got {resolved_timeout!r}."
            )
        self.timeout_seconds = float(resolved_timeout)
        self.temperature = float(temperature)
        self._client_factory = client_factory
        self._client: Any | None = None

    def _get_client(self) -> Any:
        """Lazily construct the Gen AI client, failing clearly if API key is missing."""
        if self._api_key is None:
            raise LLMConfigurationError(
                "Gemini API key is missing. Set GEMINI_API_KEY in your environment or .env file."
            )

        if self._client is None:
            timeout_ms = max(1000, int(self.timeout_seconds * 1000))
            if self._client_factory is not None:
                self._client = self._client_factory(self._api_key, timeout_ms)
            else:
                self._client = genai.Client(
                    api_key=self._api_key,
                    http_options=types.HttpOptions(timeout=timeout_ms),
                )
        return self._client

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        response_mime_type: str | None = None,
    ) -> str:
        """Generate text from Gemini using caller-supplied system and user prompts."""
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must be a non-empty string.")

        client = self._get_client()
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.temperature if temperature is None else float(temperature),
        }
        if response_mime_type is not None:
            config_kwargs["response_mime_type"] = response_mime_type

        config = types.GenerateContentConfig(**config_kwargs)

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
        except LLMError:
            raise
        except genai_errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            raise LLMError(
                f"Gemini API request failed (status={status_code})."
            ) from exc
        except TimeoutError as exc:
            raise LLMError("Gemini API request timed out.") from exc
        except Exception as exc:
            exc_name = type(exc).__name__
            if "Timeout" in exc_name:
                raise LLMError("Gemini API request timed out.") from exc
            raise LLMError(
                f"Gemini API call failed ({exc_name})."
            ) from exc

        answer_text = getattr(response, "text", None)
        if not isinstance(answer_text, str) or not answer_text.strip():
            raise LLMError("Gemini API returned an empty response.")

        return answer_text.strip()

    def generate_answer(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> str:
        """Generate a passage-grounded answer using Gemini."""
        user_prompt = build_qa_user_prompt(question, passages)
        return self.generate_text(
            system_prompt=GROUNDED_QA_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
