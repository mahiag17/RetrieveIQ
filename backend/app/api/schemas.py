"""Pydantic request and response schemas for RetrieveIQ API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.analysis.claims import ClaimPolarity  # noqa: E402
from app.analysis.contradictions import (  # noqa: E402
    ComparisonOutcome,
    ConfidenceLevel,
    ContradictionCategory,
    DEFAULT_MAX_CANDIDATE_PAIRS,
    MAX_ALLOWED_CANDIDATE_PAIRS,
)
from app.config import get_settings
from app.retrieval.multi_doc import (
    DEFAULT_TOP_K_PER_DOC,
    MAX_CANDIDATE_K,
    MAX_TOTAL_PASSAGES,
    MIN_MULTI_DOC_SELECTION,
    MIN_TOTAL_PASSAGES,
)
from app.retrieval.tenant import MAX_SELECTED_DOC_IDS, normalize_doc_ids_filter


class ErrorResponse(BaseModel):
    """Standard JSON error payload returned by RetrieveIQ HTTP endpoints."""

    detail: str


class ValidationErrorDetailItem(BaseModel):
    """Single validation failure item matching FastAPI's HTTP 422 response."""

    loc: list[str | int]
    msg: str
    type: str
    input: Any = None
    ctx: dict[str, Any] | None = None


class HTTPValidationErrorResponse(BaseModel):
    """HTTP 422 validation error response matching FastAPI's RequestValidationError payload."""

    detail: list[ValidationErrorDetailItem]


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


class DocumentUploadResponse(BaseModel):
    """Accepted upload response returned by POST /documents (HTTP 202)."""

    doc_id: str
    title: str
    filename: str
    page_count: int = Field(..., ge=1)
    status: str
    is_shared: bool = False
    message: str
    created_at: datetime


class DocumentSummaryResponse(BaseModel):
    """Compact document item returned in paginated GET /documents results."""

    model_config = ConfigDict(from_attributes=True)

    doc_id: str
    title: str
    filename: str
    page_count: int = Field(..., ge=1)
    status: str
    is_shared: bool = False
    chunk_count: int = Field(..., ge=0)
    created_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated list of documents returned by GET /documents."""

    items: list[DocumentSummaryResponse]
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)


class DocumentDetailResponse(BaseModel):
    """Full document metadata returned by GET /documents/{doc_id}."""

    doc_id: str
    title: str
    filename: str
    page_count: int = Field(..., ge=1)
    status: str
    is_shared: bool = False
    chunk_count: int = Field(..., ge=0)
    error_message: str | None = None
    created_at: datetime


class DocumentStatusResponse(BaseModel):
    """Processing status payload returned by GET /documents/{doc_id}/status."""

    doc_id: str
    status: str
    is_shared: bool = False
    page_count: int = Field(..., ge=1)
    chunk_count: int = Field(..., ge=0)
    error_message: str | None = None
    created_at: datetime


class DocumentDeleteResponse(BaseModel):
    """Coordinated deletion summary returned by DELETE /documents/{doc_id}."""

    doc_id: str
    deleted: bool
    chunks_deleted: int = Field(..., ge=0)
    vectors_deleted: bool
    file_deleted: bool


class ConversationCreateRequest(BaseModel):
    """Request payload for POST /conversations."""

    title: str | None = Field(
        default=None,
        max_length=255,
        description="Optional conversation title (defaults to 'New Conversation').",
    )

    @field_validator("title")
    @classmethod
    def _validate_title_not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("title must not be empty or whitespace-only when provided.")
        return stripped


class ConversationResponse(BaseModel):
    """Conversation metadata returned by conversation create/get/list endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    title: str
    message_count: int = Field(..., ge=0)
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated list of user conversations returned by GET /conversations."""

    items: list[ConversationResponse]
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)


class ConversationDeleteResponse(BaseModel):
    """Deletion summary returned by DELETE /conversations/{conversation_id}."""

    id: UUID
    deleted: bool
    messages_deleted: int = Field(..., ge=0)


class MessageCitationResponse(BaseModel):
    """Persisted citation provenance attached to a historical message."""

    id: UUID
    citation_number: int | None = Field(default=None, ge=1)
    chunk_id: str
    doc_id: str
    document_title: str
    page: int = Field(..., ge=1)
    excerpt: str | None = Field(
        default=None,
        description="Verbatim supporting chunk text from DocumentChunk.text, or null if unavailable.",
    )
    created_at: datetime


class MessageCreateRequest(BaseModel):
    """Request payload for submitting a user message in a conversation."""

    role: Literal["user"] = Field(
        default="user",
        description="Message role (clients may submit 'user' messages only).",
    )
    content: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="Non-empty user question or follow-up message.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Optional final retrieval passage count for the agent.",
    )
    candidate_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional hybrid candidate pool size prior to reranking.",
    )
    doc_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional document identifier filter.",
    )
    doc_ids: list[str] | None = Field(
        default=None,
        description=(
            f"Optional list of 1–{MAX_SELECTED_DOC_IDS} unique document identifiers "
            "to restrict retrieval."
        ),
    )
    max_retries: int | None = Field(
        default=None,
        ge=0,
        le=2,
        description="Optional query rewrite retry cap (0–2).",
    )
    client_message_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional client-generated idempotency key reused when retrying.",
    )
    retry_message_id: UUID | None = Field(
        default=None,
        description="Optional existing user message UUID in the same conversation to retry.",
    )

    @field_validator("content")
    @classmethod
    def _validate_content_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("content must not be empty or whitespace-only.")
        return stripped

    @field_validator("top_k", "candidate_k", "max_retries", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Numeric retrieval parameter must be an integer, not a boolean.")
        return value

    @field_validator("top_k")
    @classmethod
    def _validate_msg_top_k_upper_bound(cls, value: int | None) -> int | None:
        if value is None:
            return None
        max_top_k = get_settings().retrieval_max_top_k
        if value > max_top_k:
            raise ValueError(f"top_k must not exceed {max_top_k}.")
        return value

    @field_validator("doc_id", "client_message_id")
    @classmethod
    def _validate_msg_optional_slug(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Optional string identifier must not be empty when provided.")
        return stripped

    @field_validator("doc_ids")
    @classmethod
    def _validate_msg_doc_ids(cls, value: list[str] | None) -> list[str] | None:
        normalized = normalize_doc_ids_filter(value, max_docs=MAX_SELECTED_DOC_IDS)
        if normalized is None:
            return None
        for item in normalized:
            if len(item) > 128:
                raise ValueError(
                    "Each doc_ids entry must be at most 128 characters long."
                )
        return list(normalized)

    @model_validator(mode="after")
    def _validate_mutually_exclusive_doc_filters(self) -> "MessageCreateRequest":
        if self.doc_id is not None and self.doc_ids is not None:
            raise ValueError("Specify either doc_id or doc_ids, not both.")
        return self


class MessageResponse(BaseModel):
    """Serialized conversation message with any persisted citations."""

    id: UUID
    conversation_id: UUID
    role: Literal["user", "assistant", "system"]
    content: str
    client_message_id: str | None = None
    citations: list[MessageCitationResponse] = Field(default_factory=list)
    created_at: datetime


class MessageListResponse(BaseModel):
    """Chronological paginated message history for a conversation."""

    conversation_id: UUID
    items: list[MessageResponse]
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)


class ConversationTurnResponse(BaseModel):
    """Agent-generated turn response containing user & assistant messages and citations."""

    conversation_id: UUID
    user_message: MessageResponse
    assistant_message: MessageResponse
    citations: list[MessageCitationResponse] = Field(default_factory=list)
    abstained: bool
    retrieval_attempts: int = Field(..., ge=0)
    retry_count: int = Field(..., ge=0)
    evidence_grade: str | None = None
    verification_is_valid: bool


class EvaluationRunListItemResponse(BaseModel):
    """Compact metadata for an evaluation run returned in GET /evaluations."""

    id: UUID
    run_name: str
    status: str
    run_format: Literal["phase6", "phase7", "unknown"]
    phase: str | None = None
    schema_version: str | None = None
    evaluated_at: str | None = None
    created_at: datetime
    config: dict[str, Any] = Field(default_factory=dict)
    methods: list[str] = Field(default_factory=list)
    pipelines: list[str] = Field(default_factory=list)
    counts: dict[str, Any] | None = None
    corpus: dict[str, Any] | None = None
    has_paired_comparison: bool = False
    has_per_question: bool = False


class EvaluationRunListResponse(BaseModel):
    """Paginated list of evaluation runs returned by GET /evaluations."""

    items: list[EvaluationRunListItemResponse]
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)


class EvaluationRunDetailResponse(BaseModel):
    """Full stored evaluation run payload returned by GET /evaluations/{run_id}."""

    id: UUID
    run_name: str
    status: str
    run_format: Literal["phase6", "phase7", "unknown"]
    created_at: datetime
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)


class Phase6MethodSummaryResponse(BaseModel):
    """Compact summary for a single Phase 6 retrieval method (without per-question lists)."""

    model_config = ConfigDict(extra="allow")

    method: str
    metrics: dict[str, Any] | None = None
    latency: dict[str, Any] | None = None
    warmup: dict[str, Any] | None = None
    unanswerable_diagnostics: dict[str, Any] | None = None


class Phase7PipelineSummaryResponse(BaseModel):
    """Compact summary for a single Phase 7 evaluation pipeline (without per-question lists)."""

    model_config = ConfigDict(extra="allow")

    pipeline: str
    total_questions: int | None = None
    completed_questions: int | None = None
    error_count: int | None = None
    errors: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_final_attempt: dict[str, Any] | None = None
    retrieval_cumulative_pool: dict[str, Any] | None = None
    answer_quality: dict[str, Any] | None = None
    citation_quality: dict[str, Any] | None = None
    abstention_quality: dict[str, Any] | None = None
    agent_retry_diagnostics: dict[str, Any] | None = None
    latency: dict[str, Any] | None = None
    gemini_cost: dict[str, Any] | None = None


class EvaluationRunSummaryResponse(BaseModel):
    """Frontend-friendly evaluation summary preserving Phase 6 and Phase 7 formats."""

    id: UUID
    run_name: str
    status: str
    run_format: Literal["phase6", "phase7", "unknown"]
    phase: str | None = None
    run_status: str | None = None
    schema_version: str | None = None
    evaluated_at: str | None = None
    created_at: datetime
    benchmark_version: str | None = None
    benchmark_sha256: str | None = None
    qrels_sha256: str | None = None
    qrels_reviewed: bool | None = None
    corpus: dict[str, Any] | None = None
    counts: dict[str, Any] | None = None
    warmup: dict[str, Any] | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    methods: dict[str, Phase6MethodSummaryResponse] | None = None
    pipelines: dict[str, Phase7PipelineSummaryResponse] | None = None
    paired_comparison: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    extra_metrics: dict[str, Any] = Field(default_factory=dict)


class EvaluationQuestionItemResponse(BaseModel):
    """Per-question evaluation entry preserving Phase 6 method or Phase 7 pipeline data."""

    model_config = ConfigDict(extra="allow")

    question_id: str | None = None
    question_type: str | None = None
    is_answerable: bool | None = None
    expected_doc_id: str | None = None
    expected_page: int | None = None
    pipelines: dict[str, dict[str, Any]] | None = None
    methods: dict[str, dict[str, Any]] | None = None


class EvaluationQuestionListResponse(BaseModel):
    """Paginated per-question evaluation results returned by GET /evaluations/{run_id}/questions."""

    run_id: UUID
    run_name: str
    status: str
    run_format: Literal["phase6", "phase7", "unknown"]
    available: bool
    message: str | None = None
    items: list[EvaluationQuestionItemResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)


class AuthRegisterRequest(BaseModel):
    """Request payload for POST /auth/register."""

    email: str = Field(
        ...,
        min_length=3,
        max_length=320,
        description="User email address (normalized to lowercase).",
    )
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="Account password (8–128 characters).",
    )

    @field_validator("email")
    @classmethod
    def _normalize_register_email(cls, value: str) -> str:
        from app.services.auth import normalize_email

        return normalize_email(value)

    @field_validator("password")
    @classmethod
    def _validate_register_password(cls, value: str) -> str:
        from app.auth.passwords import validate_password_strength

        return validate_password_strength(value)


class AuthLoginRequest(BaseModel):
    """Request payload for POST /auth/login."""

    email: str = Field(
        ...,
        min_length=1,
        max_length=320,
        description="Registered user email address.",
    )
    password: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="User account password.",
    )

    @field_validator("email")
    @classmethod
    def _normalize_login_email(cls, value: str) -> str:
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("email must not be empty or whitespace-only.")
        return stripped


class UserPublicResponse(BaseModel):
    """Safe public user representation (never includes password_hash)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    is_active: bool
    role: str
    created_at: datetime


class AuthTokenResponse(BaseModel):
    """Bearer access token response returned on registration and login."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(..., ge=1)
    user: UserPublicResponse


ComparisonVerificationStatus = Literal[
    "verified",
    "partially_verified",
    "rejected",
    "not_applicable",
]


class DocumentCompareRequest(BaseModel):
    """Request payload for POST /documents/compare."""

    model_config = ConfigDict(extra="forbid")

    doc_ids: list[str] = Field(
        ...,
        description=(
            f"List of {MIN_MULTI_DOC_SELECTION}–{MAX_SELECTED_DOC_IDS} distinct "
            "completed document IDs to compare."
        ),
    )
    focus_topic: str | None = Field(
        default=None,
        max_length=300,
        description="Optional research question or topic to focus claim extraction and comparison.",
    )
    top_k_per_doc: int = Field(
        default=DEFAULT_TOP_K_PER_DOC,
        ge=1,
        description="Maximum balanced passages retrieved per selected document.",
    )
    candidate_k: int | None = Field(
        default=None,
        ge=1,
        le=MAX_CANDIDATE_K,
        description=f"Optional hybrid candidate pool size (1–{MAX_CANDIDATE_K}).",
    )
    max_total_passages: int | None = Field(
        default=None,
        ge=MIN_TOTAL_PASSAGES,
        le=MAX_TOTAL_PASSAGES,
        description=(
            f"Optional total passage cap ({MIN_TOTAL_PASSAGES}–{MAX_TOTAL_PASSAGES}, "
            "must be >= selected document count)."
        ),
    )
    max_candidate_pairs: int = Field(
        default=DEFAULT_MAX_CANDIDATE_PAIRS,
        ge=1,
        le=MAX_ALLOWED_CANDIDATE_PAIRS,
        description=f"Maximum candidate claim pairs evaluated by detector (1–{MAX_ALLOWED_CANDIDATE_PAIRS}).",
    )

    @field_validator(
        "top_k_per_doc",
        "candidate_k",
        "max_total_passages",
        "max_candidate_pairs",
        mode="before",
    )
    @classmethod
    def _reject_bool_or_float_compare_ints(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Numeric comparison parameter must be an integer, not a boolean.")
        if isinstance(value, float):
            raise ValueError("Numeric comparison parameter must be an integer, not a float.")
        return value

    @field_validator("doc_ids")
    @classmethod
    def _validate_compare_doc_ids(cls, value: list[str]) -> list[str]:
        if len(value) < MIN_MULTI_DOC_SELECTION:
            raise ValueError(
                f"doc_ids must contain at least {MIN_MULTI_DOC_SELECTION} document IDs."
            )
        if len(value) > MAX_SELECTED_DOC_IDS:
            raise ValueError(
                f"doc_ids cannot contain more than {MAX_SELECTED_DOC_IDS} document IDs."
            )

        seen: set[str] = set()
        cleaned: list[str] = []
        for idx, raw_id in enumerate(value):
            stripped = raw_id.strip()
            if not stripped:
                raise ValueError(f"doc_ids[{idx}] must not be empty or whitespace-only.")
            if len(stripped) > 128:
                raise ValueError(
                    f"doc_ids[{idx}] must be at most 128 characters long."
                )
            if stripped in seen:
                raise ValueError(
                    f"doc_ids must not contain duplicate document IDs ({stripped!r})."
                )
            seen.add(stripped)
            cleaned.append(stripped)
        return cleaned

    @field_validator("focus_topic")
    @classmethod
    def _validate_compare_focus_topic(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError(
                "focus_topic must not be empty or whitespace-only when provided."
            )
        return stripped

    @field_validator("top_k_per_doc")
    @classmethod
    def _validate_compare_top_k_per_doc(cls, value: int) -> int:
        max_top_k = get_settings().retrieval_max_top_k
        if value > max_top_k:
            raise ValueError(f"top_k_per_doc must not exceed {max_top_k}.")
        return value

    @model_validator(mode="after")
    def _validate_total_passages_covers_docs(self) -> "DocumentCompareRequest":
        if (
            self.max_total_passages is not None
            and self.max_total_passages < len(self.doc_ids)
        ):
            raise ValueError(
                f"max_total_passages ({self.max_total_passages}) must be at least "
                f"the number of selected documents ({len(self.doc_ids)})."
            )
        return self


class ComparedDocumentSummary(BaseModel):
    """Per-document summary and evidence coverage metrics for a comparison run."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    title: str
    page_count: int = Field(..., ge=1)
    is_shared: bool = False
    retrieved_passage_count: int = Field(..., ge=0)
    extracted_claim_count: int = Field(..., ge=0)
    has_sufficient_evidence: bool


class ComparisonExtractedClaimResponse(BaseModel):
    """Verified extracted claim with passage provenance."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    doc_id: str
    document_title: str
    chunk_id: str
    page: int = Field(..., ge=1)
    claim_text: str
    topic: str
    metric: str | None = None
    dataset: str | None = None
    setting: str | None = None
    reported_value: str | None = None
    polarity: ClaimPolarity | None = None
    evidence_span: str | None = None
    source_excerpt: str


class ComparisonFindingResponse(BaseModel):
    """Structured cross-document comparison finding with verified dual provenance."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    outcome: ComparisonOutcome
    category: ContradictionCategory | None = None

    claim_a_id: str
    doc_a_id: str
    doc_a_title: str
    chunk_a_id: str
    page_a: int = Field(..., ge=1)
    claim_a_text: str
    source_excerpt_a: str
    evidence_span_a: str | None = None

    claim_b_id: str
    doc_b_id: str
    doc_b_title: str
    chunk_b_id: str
    page_b: int = Field(..., ge=1)
    claim_b_text: str
    source_excerpt_b: str
    evidence_span_b: str | None = None

    explanation: str
    setting_differences: str | None = None
    confidence: ConfidenceLevel
    uncertainty_reason: str | None = None


class ComparisonCountsResponse(BaseModel):
    """Aggregate pipeline counts across retrieval, claim extraction, and verification."""

    model_config = ConfigDict(extra="forbid")

    selected_document_count: int = Field(..., ge=2)
    total_passages_retrieved: int = Field(..., ge=0)
    raw_extracted_claim_count: int = Field(..., ge=0)
    extracted_claim_count: int = Field(..., ge=0)
    claim_rejection_count: int = Field(..., ge=0)
    comparable_pair_count: int = Field(..., ge=0)
    incomparable_pair_count: int = Field(..., ge=0)
    excluded_same_doc_count: int = Field(..., ge=0)
    excluded_same_chunk_count: int = Field(..., ge=0)
    insufficient_evidence_pair_count: int = Field(..., ge=0)
    skipped_over_cap_count: int = Field(..., ge=0)
    verified_finding_count: int = Field(..., ge=0)
    rejected_finding_count: int = Field(..., ge=0)
    contradiction_count: int = Field(..., ge=0)
    no_contradiction_count: int = Field(..., ge=0)
    incomparable_count: int = Field(..., ge=0)
    uncertain_count: int = Field(..., ge=0)
    insufficient_evidence_count: int = Field(..., ge=0)


class DocumentCompareResponse(BaseModel):
    """Structured response returned by POST /documents/compare."""

    model_config = ConfigDict(extra="forbid")

    comparison_id: UUID
    focus_topic: str | None = None
    selected_doc_ids: list[str]
    documents: list[ComparedDocumentSummary]
    per_doc_passage_counts: dict[str, int]
    coverage_warnings: list[str] = Field(default_factory=list)
    claims: list[ComparisonExtractedClaimResponse] = Field(default_factory=list)
    findings: list[ComparisonFindingResponse] = Field(default_factory=list)
    counts: ComparisonCountsResponse
    abstained: bool
    abstention_reason: str | None = None
    verification_status: ComparisonVerificationStatus
    verification_is_valid: bool
    semantic_faithfulness_checked: bool = False
    verification_limitations: str
    rejection_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_verification_invariants(self) -> "DocumentCompareResponse":
        if self.semantic_faithfulness_checked:
            raise ValueError(
                "semantic_faithfulness_checked must remain False for structural provenance verification."
            )
        verified_count = self.counts.verified_finding_count
        rejected_count = self.counts.rejected_finding_count
        if verified_count != len(self.findings):
            raise ValueError(
                "counts.verified_finding_count must match len(findings)."
            )
        if self.verification_status == "verified":
            if not self.verification_is_valid or rejected_count != 0 or verified_count == 0:
                raise ValueError(
                    "verification_status='verified' requires verification_is_valid=True, "
                    "verified_finding_count > 0, and rejected_finding_count == 0."
                )
        elif self.verification_status == "partially_verified":
            if self.verification_is_valid or verified_count == 0 or rejected_count == 0:
                raise ValueError(
                    "verification_status='partially_verified' requires verification_is_valid=False, "
                    "verified_finding_count > 0, and rejected_finding_count > 0."
                )
        elif self.verification_status == "rejected":
            if self.verification_is_valid or verified_count != 0 or rejected_count == 0:
                raise ValueError(
                    "verification_status='rejected' requires verification_is_valid=False, "
                    "verified_finding_count == 0, and rejected_finding_count > 0."
                )
        elif self.verification_status == "not_applicable":
            if not self.verification_is_valid or verified_count != 0 or rejected_count != 0:
                raise ValueError(
                    "verification_status='not_applicable' requires verification_is_valid=True, "
                    "verified_finding_count == 0, and rejected_finding_count == 0."
                )
        return self
