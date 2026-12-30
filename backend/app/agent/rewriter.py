"""Query rewriting for RetrieveIQ's iterative retrieval retry loop."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from app.agent.prompts import QUERY_REWRITER_SYSTEM_PROMPT, build_query_rewriter_prompt
from app.llm.base import LLMError
from app.llm.gemini import GeminiLLM

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_WHITESPACE_RE = re.compile(r"\s+")


class RewriterError(RuntimeError):
    """Raised when query rewriting fails or produces invalid output."""


def normalize_query_for_dedup(query: str) -> str:
    """Normalize a query string to detect repeated search attempts reliably."""
    if not isinstance(query, str):
        return ""
    return _WHITESPACE_RE.sub(" ", query.strip().lower())


class BaseQueryRewriter(ABC):
    """Abstract interface for rewriting underperforming search queries."""

    @abstractmethod
    def rewrite(
        self,
        original_question: str,
        current_query: str,
        query_history: Sequence[str],
        grade_reason: str,
    ) -> str:
        """Return an alternative search query preserving ``original_question`` intent."""


def parse_rewritten_query(raw_text: str) -> str:
    """Parse rewritten query from JSON (or plain text fallback) and validate non-empty."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RewriterError("Query rewriter returned an empty response.")

    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    if cleaned.startswith("{"):
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise RewriterError(
                f"Query rewriter returned invalid JSON: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise RewriterError("Query rewriter JSON root must be an object.")
        candidate = payload.get("rewritten_query") or payload.get("query")
        if not isinstance(candidate, str) or not candidate.strip():
            raise RewriterError(
                "Query rewriter JSON must contain a non-empty 'rewritten_query' string."
            )
        return _WHITESPACE_RE.sub(" ", candidate.strip())

    # If the model wrapped JSON with surrounding prose, try extracting the JSON object cleanly.
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        snippet = cleaned[brace_start : brace_end + 1]
        try:
            embedded = json.loads(snippet)
        except json.JSONDecodeError as exc:
            raise RewriterError(
                f"Query rewriter returned malformed embedded JSON: {exc}"
            ) from exc
        if isinstance(embedded, dict):
            candidate = embedded.get("rewritten_query") or embedded.get("query")
            if isinstance(candidate, str) or candidate is not None:
                if not isinstance(candidate, str) or not candidate.strip():
                    raise RewriterError(
                        "Query rewriter JSON must contain a non-empty 'rewritten_query' string."
                    )
                return _WHITESPACE_RE.sub(" ", candidate.strip())

    # Allow plain single-string response if caller stub returns direct query text.
    normalized = _WHITESPACE_RE.sub(" ", cleaned)
    if not normalized:
        raise RewriterError("Query rewriter produced a blank query.")
    return normalized


class GeminiQueryRewriter(BaseQueryRewriter):
    """Gemini-backed query rewriter reusing project GeminiLLM settings."""

    def __init__(
        self,
        llm: GeminiLLM | None = None,
        *,
        text_generator: Callable[..., str] | None = None,
        temperature: float = 0.2,
    ) -> None:
        self.temperature = float(temperature)
        self._text_generator = text_generator
        self._llm = llm

    def _get_llm(self) -> GeminiLLM:
        if self._llm is None:
            self._llm = GeminiLLM(temperature=self.temperature)
        return self._llm

    def rewrite(
        self,
        original_question: str,
        current_query: str,
        query_history: Sequence[str],
        grade_reason: str,
    ) -> str:
        """Generate a distinct search query based on prior attempts and missing evidence."""
        user_prompt = build_query_rewriter_prompt(
            original_question=original_question,
            current_query=current_query,
            query_history=query_history,
            grade_reason=grade_reason,
        )
        try:
            if self._text_generator is not None:
                raw_text = self._text_generator(
                    system_prompt=QUERY_REWRITER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=self.temperature,
                    response_mime_type="application/json",
                )
            else:
                raw_text = self._get_llm().generate_text(
                    system_prompt=QUERY_REWRITER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=self.temperature,
                    response_mime_type="application/json",
                )
        except LLMError as exc:
            raise RewriterError(f"Query rewriter LLM call failed: {exc}") from exc
        except Exception as exc:
            raise RewriterError(f"Unexpected query rewriter failure: {exc}") from exc

        return parse_rewritten_query(raw_text)
