"""Pydantic request and response schemas for RetrieveIQ API endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from app.config import get_settings


class ChatRequest(BaseModel):
    """Input payload for POST /chat."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural-language research question to answer from indexed papers.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Number of dense-retrieved passages to supply to the LLM.",
    )
    doc_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional document identifier filter.",
    )

    @field_validator("question")
    @classmethod
    def _validate_question_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty or whitespace-only.")
        return stripped

    @field_validator("top_k", mode="before")
    @classmethod
    def _reject_bool_top_k(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("top_k must be an integer, not a boolean.")
        return value

    @field_validator("top_k")
    @classmethod
    def _validate_top_k_upper_bound(cls, value: int | None) -> int | None:
        if value is None:
            return None
        max_top_k = get_settings().retrieval_max_top_k
        if value > max_top_k:
            raise ValueError(f"top_k must not exceed {max_top_k}.")
        return value

    @field_validator("doc_id")
    @classmethod
    def _validate_doc_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("doc_id must not be empty when provided.")
        return stripped


class CitationResponse(BaseModel):
    """Verified page-level citation metadata returned by POST /chat."""

    citation_number: int = Field(..., ge=1)
    doc_id: str
    document_title: str
    page: int = Field(..., ge=1)
    chunk_id: str


class ChatResponse(BaseModel):
    """Grounded answer response with structured page-level citations."""

    question: str
    answer: str
    citations: list[CitationResponse]
    retrieved_passages: int = Field(..., ge=0)
