"""Evidence sufficiency grading for RetrieveIQ's research agent."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, TypedDict

from app.agent.prompts import EVIDENCE_GRADER_SYSTEM_PROMPT, build_evidence_grader_prompt
from app.agent.state import EvidenceGrade
from app.llm.base import LLMError
from app.llm.gemini import GeminiLLM
from app.retrieval.dense import RetrievedPassage

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


class GradingError(RuntimeError):
    """Raised when evidence grading fails or returns malformed output."""


class EvidenceGradingResult(TypedDict):
    """Structured outcome returned by an evidence grader."""

    grade: EvidenceGrade
    reason: str
    relevant_chunk_ids: list[str]


class BaseEvidenceGrader(ABC):
    """Abstract interface for judging whether retrieved passages answer a question."""

    @abstractmethod
    def grade(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> EvidenceGradingResult:
        """Grade whether ``passages`` sufficiently support answering ``question``."""


def parse_grading_response(
    raw_text: str,
    candidate_passages: Sequence[RetrievedPassage],
) -> EvidenceGradingResult:
    """Parse and strictly validate JSON grader output against candidate chunk IDs."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise GradingError("Grader returned an empty response.")

    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GradingError(f"Grader response is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise GradingError(
            f"Grader JSON root must be an object, got {type(payload).__name__}."
        )

    raw_grade = payload.get("grade")
    if not isinstance(raw_grade, str) or raw_grade.strip().lower() not in (
        "sufficient",
        "insufficient",
    ):
        raise GradingError(
            f"Grader returned invalid 'grade' value: {raw_grade!r}."
        )
    grade: EvidenceGrade = raw_grade.strip().lower()  # type: ignore[assignment]

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise GradingError("Grader response must include a non-empty 'reason' string.")

    raw_ids = payload.get("relevant_chunk_ids")
    if not isinstance(raw_ids, list):
        raise GradingError(
            "Grader response must include 'relevant_chunk_ids' as a list."
        )

    valid_candidate_ids = {p["chunk_id"] for p in candidate_passages}
    selected_ids: list[str] = []
    seen: set[str] = set()
    for cid in raw_ids:
        if not isinstance(cid, str):
            raise GradingError(
                f"Grader returned non-string chunk_id in relevant_chunk_ids: {cid!r}."
            )
        normalized = cid.strip()
        if normalized in valid_candidate_ids and normalized not in seen:
            seen.add(normalized)
            selected_ids.append(normalized)

    if grade == "sufficient" and not selected_ids:
        raise GradingError(
            "Grader marked evidence 'sufficient' without any valid candidate chunk_id."
        )

    if grade == "insufficient":
        selected_ids = []

    return {
        "grade": grade,
        "reason": reason.strip(),
        "relevant_chunk_ids": selected_ids,
    }


class GeminiEvidenceGrader(BaseEvidenceGrader):
    """Gemini-backed evidence grader with optional configurable score threshold."""

    def __init__(
        self,
        llm: GeminiLLM | None = None,
        *,
        text_generator: Callable[..., str] | None = None,
        score_threshold: float | None = None,
        temperature: float = 0.0,
    ) -> None:
        if score_threshold is not None and (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
        ):
            raise ValueError(
                f"score_threshold must be numeric or None, got {score_threshold!r}."
            )
        self.score_threshold = (
            float(score_threshold) if score_threshold is not None else None
        )
        self.temperature = float(temperature)
        self._text_generator = text_generator
        self._llm = llm

    def _get_llm(self) -> GeminiLLM:
        if self._llm is None:
            self._llm = GeminiLLM(temperature=self.temperature)
        return self._llm

    def grade(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> EvidenceGradingResult:
        """Judge passage sufficiency using optional configured threshold and LLM grading."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        if not passages:
            return {
                "grade": "insufficient",
                "reason": "No candidate passages were retrieved for the query.",
                "relevant_chunk_ids": [],
            }

        # Disabled by default (score_threshold=None). Only applied when explicitly set.
        if self.score_threshold is not None:
            top_score = max(float(p["score"]) for p in passages)
            if top_score < self.score_threshold:
                return {
                    "grade": "insufficient",
                    "reason": (
                        f"Maximum retrieval score ({top_score:.4f}) is below configured "
                        f"score_threshold ({self.score_threshold:.4f})."
                    ),
                    "relevant_chunk_ids": [],
                }

        user_prompt = build_evidence_grader_prompt(question, passages)
        try:
            if self._text_generator is not None:
                raw_text = self._text_generator(
                    system_prompt=EVIDENCE_GRADER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=self.temperature,
                    response_mime_type="application/json",
                )
            else:
                raw_text = self._get_llm().generate_text(
                    system_prompt=EVIDENCE_GRADER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=self.temperature,
                    response_mime_type="application/json",
                )
        except LLMError as exc:
            raise GradingError(f"Evidence grader LLM call failed: {exc}") from exc
        except Exception as exc:
            raise GradingError(f"Unexpected evidence grader failure: {exc}") from exc

        return parse_grading_response(raw_text, passages)
