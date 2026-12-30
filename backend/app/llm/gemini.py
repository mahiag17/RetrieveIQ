"""Google Gemini LLM client using the official Google Gen AI Python SDK."""

from __future__ import annotations

import logging
import os
import random
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import get_settings
from app.llm.base import BaseLLM, LLMConfigurationError, LLMError
from app.llm.prompts import GROUNDED_QA_SYSTEM_PROMPT, build_qa_user_prompt
from app.retrieval.dense import RetrievedPassage

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRY_ATTEMPTS = 3
DEFAULT_RETRY_BASE_SECONDS = 1.0
DEFAULT_RETRY_MAX_SECONDS = 8.0

_TRANSIENT_HTTP_CODES = frozenset({408, 429, 502, 503, 504})
_PERMANENT_HTTP_CODES = frozenset({400, 401, 403, 404, 422})
_TRANSIENT_STATUS_RE = re.compile(r"\b(?:408|429|502|503|504)\b")
_TRANSIENT_TEXT_MARKERS = (
    "resource_exhausted",
    "rate limit",
    "rate_limit",
    "quota",
    "too many requests",
    "service unavailable",
    "unavailable",
    "timed out",
    "timeout",
    "deadline exceeded",
)
_PERMANENT_TEXT_MARKERS = (
    "api key",
    "permission denied",
    "unauthenticated",
    "invalid argument",
    "bad request",
)
_SECRET_REDACTION_RE = re.compile(
    r"(AIza[0-9A-Za-z_-]{10,}|Bearer\s+\S+)", re.IGNORECASE
)


def _redact_secrets(text: str) -> str:
    return _SECRET_REDACTION_RE.sub("[REDACTED]", text)


def _classify_gemini_exception(exc: Exception) -> tuple[bool, LLMError]:
    """Classify a Gemini SDK/network exception into (is_transient, wrapped_LLMError)."""
    raw_msg = _redact_secrets(str(exc))
    lowered = raw_msg.lower()

    if isinstance(exc, genai_errors.APIError):
        status_code = getattr(exc, "code", None)
        wrapped = LLMError(f"Gemini API request failed (status={status_code}).")
        if status_code in _PERMANENT_HTTP_CODES:
            return False, wrapped
        if status_code in _TRANSIENT_HTTP_CODES:
            return True, wrapped
        if any(marker in lowered for marker in _PERMANENT_TEXT_MARKERS):
            return False, wrapped
        if any(marker in lowered for marker in _TRANSIENT_TEXT_MARKERS) or _TRANSIENT_STATUS_RE.search(lowered):
            return True, wrapped
        return False, wrapped

    if isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__:
        return True, LLMError("Gemini API request timed out.")

    exc_name = type(exc).__name__
    if any(marker in lowered for marker in _PERMANENT_TEXT_MARKERS):
        return False, LLMError(f"Gemini API call failed ({exc_name}).")
    if any(marker in lowered for marker in _TRANSIENT_TEXT_MARKERS) or _TRANSIENT_STATUS_RE.search(lowered):
        return True, LLMError(
            f"Gemini API call failed ({exc_name}: service unavailable)."
        )
    return False, LLMError(f"Gemini API call failed ({exc_name}).")


class GeminiLLM(BaseLLM):
    """Grounded answer generator backed by Google's Gemini API."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        temperature: float = 0.2,
        *,
        max_attempts: int = DEFAULT_MAX_RETRY_ATTEMPTS,
        backoff_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
        max_backoff_seconds: float = DEFAULT_RETRY_MAX_SECONDS,
        max_retry_duration_seconds: float | None = None,
        client_factory: Callable[[str, int], Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        jitter_fn: Callable[[float, float], float] | None = None,
        clock_fn: Callable[[], float] | None = None,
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

        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError(f"max_attempts must be a positive integer, got {max_attempts!r}.")
        self.max_attempts = max_attempts

        if isinstance(backoff_base_seconds, bool) or backoff_base_seconds < 0:
            raise ValueError("backoff_base_seconds must be non-negative.")
        if isinstance(max_backoff_seconds, bool) or max_backoff_seconds < 0:
            raise ValueError("max_backoff_seconds must be non-negative.")
        self.backoff_base_seconds = float(backoff_base_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)

        default_budget = max(self.timeout_seconds * 1.5, 45.0)
        resolved_budget = (
            default_budget if max_retry_duration_seconds is None else float(max_retry_duration_seconds)
        )
        if resolved_budget <= 0:
            raise ValueError("max_retry_duration_seconds must be positive.")
        self.max_retry_duration_seconds = resolved_budget

        self._client_factory = client_factory
        self._sleep_fn = sleep_fn or time.sleep
        self._jitter_fn = jitter_fn or random.uniform
        self._clock_fn = clock_fn or time.monotonic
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

    def _compute_backoff_delay(self, retry_index: int) -> float:
        base_delay = min(
            self.max_backoff_seconds,
            self.backoff_base_seconds * (2 ** max(0, retry_index)),
        )
        jitter_cap = min(0.5, base_delay * 0.25)
        jitter = max(0.0, float(self._jitter_fn(0.0, jitter_cap))) if jitter_cap > 0 else 0.0
        return min(self.max_backoff_seconds, base_delay + jitter)

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        response_mime_type: str | None = None,
    ) -> str:
        """Generate text from Gemini with bounded retries for transient errors."""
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
        start_time = self._clock_fn()

        for attempt in range(1, self.max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
                answer_text = getattr(response, "text", None)
                if not isinstance(answer_text, str) or not answer_text.strip():
                    raise LLMError("Gemini API returned an empty response.")
                return answer_text.strip()
            except LLMConfigurationError:
                raise
            except LLMError:
                raise
            except Exception as exc:
                is_transient, wrapped_error = _classify_gemini_exception(exc)
                if not is_transient or attempt >= self.max_attempts:
                    raise wrapped_error from exc

                delay = self._compute_backoff_delay(attempt - 1)
                elapsed = max(0.0, self._clock_fn() - start_time)
                if elapsed + delay > self.max_retry_duration_seconds:
                    logger.warning(
                        "Gemini retry skipped (elapsed=%.2fs, delay=%.2fs, budget=%.2fs): %s",
                        elapsed,
                        delay,
                        self.max_retry_duration_seconds,
                        wrapped_error,
                    )
                    raise wrapped_error from exc

                logger.warning(
                    "Transient Gemini error on attempt %d/%d; retrying in %.2fs: %s",
                    attempt,
                    self.max_attempts,
                    delay,
                    wrapped_error,
                )
                if delay > 0:
                    self._sleep_fn(delay)

        raise LLMError("Gemini API request failed after retry exhaustion.")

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
