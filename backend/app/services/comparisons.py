"""Multi-document research comparison service orchestrating Stage 11 pipelines."""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy.orm import Session

from app.analysis.claims import (
    BaseClaimExtractor,
    ClaimConfigurationError,
    ClaimExtractionError,
    ExtractedClaim,
    _is_claim_supported_by_passage,
)
from app.analysis.contradictions import (
    BaseContradictionDetector,
    ContradictionAnalysisResult,
    ContradictionConfigurationError,
    ContradictionDetectionError,
    DEFAULT_MAX_CANDIDATE_PAIRS,
)
from app.citations.verifier import (
    CitationVerificationError,
    CitationVerifier,
    StructuredCitationVerificationResult,
    normalize_source_excerpt,
)
from app.llm.base import LLMConfigurationError, LLMError
from app.retrieval.dispatcher import RetrievalDispatcher, RetrievalDispatcherError
from app.retrieval.multi_doc import (
    DEFAULT_MULTI_DOC_METHOD,
    DEFAULT_TOP_K_PER_DOC,
    InvalidDocumentSelectionError,
    MultiDocNotFoundError,
    MultiDocRetrievalError,
    BalancedPassage,
    retrieve_balanced_by_documents,
)
from app.retrieval.tenant import MissingTenantContextError, parse_tenant_user_id

logger = logging.getLogger(__name__)

DEFAULT_COMPARISON_RETRIEVAL_QUERY = (
    "key research findings methodology datasets metrics experimental results comparison"
)
VERIFICATION_LIMITATIONS_NOTE = (
    "Citation verification confirms structural validity and alignment with retrieved "
    "source passages only; it does not verify semantic entailment or claim faithfulness."
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RATE_LIMIT_OR_TEMP_RE = re.compile(
    r"(\b(?:429|502|503|504)\b|resource_exhausted|rate[_\s-]*limit|quota|"
    r"too many requests|service unavailable|unavailable|timed out|timeout)",
    re.IGNORECASE,
)


class ComparisonServiceError(RuntimeError):
    """Base error for multi-document comparison service failures."""


class ComparisonValidationError(ComparisonServiceError, ValueError):
    """Raised when comparison request parameters or tenant identity are invalid."""


class ComparisonNotFoundError(ComparisonServiceError):
    """Raised generically when any selected document is missing, unauthorized, or unready."""


class ComparisonConfigurationError(ComparisonServiceError):
    """Raised when required LLM configuration/API credentials are missing."""


class ComparisonProviderTemporaryError(ComparisonServiceError):
    """Raised on temporary upstream rate-limit (429), 502/503/504, or timeout errors."""


class ComparisonProviderError(ComparisonServiceError):
    """Raised on permanent LLM errors or malformed model outputs."""


class ComparisonBackendError(ComparisonServiceError):
    """Raised when retrieval, database, or internal verification infrastructure fails."""


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return chain


def _classify_analysis_error(exc: Exception, *, stage: str) -> ComparisonServiceError:
    """Classify claim/contradiction exceptions into safe HTTP-mappable service errors."""
    chain = _iter_exception_chain(exc)
    for item in chain:
        if isinstance(
            item,
            (
                ClaimConfigurationError,
                ContradictionConfigurationError,
                LLMConfigurationError,
            ),
        ):
            return ComparisonConfigurationError(
                "Language model service is not configured for document comparison."
            )

    for item in chain:
        if isinstance(item, TimeoutError):
            return ComparisonProviderTemporaryError(
                "Language model service timed out; please retry shortly."
            )
        text = str(item)
        lowered = text.lower()
        # Inspect provider-originating errors or explicit transient status markers.
        is_provider_text = (
            isinstance(item, LLMError)
            or "llm call failed" in lowered
            or (
                isinstance(item, (ClaimExtractionError, ContradictionDetectionError))
                and "not valid json" not in lowered
            )
        )
        if is_provider_text and _RATE_LIMIT_OR_TEMP_RE.search(text):
            return ComparisonProviderTemporaryError(
                "Language model service is temporarily busy or unavailable; please retry shortly."
            )

    if any(
        isinstance(item, (ClaimExtractionError, ContradictionDetectionError, LLMError))
        for item in chain
    ):
        logger.warning("Upstream model failure during comparison stage='%s'.", stage)
        return ComparisonProviderError(
            "Upstream language model returned an invalid or unusable comparison response."
        )

    logger.exception("Unexpected failure during comparison stage='%s'.", stage)
    return ComparisonBackendError("Comparison service is temporarily unavailable.")


def _filter_claims_against_retrieved_passages(
    claims: Sequence[ExtractedClaim],
    *,
    selected_doc_ids: set[str],
    passages: Sequence[BalancedPassage],
) -> tuple[list[ExtractedClaim], list[str]]:
    """Defense-in-depth provenance filter anchoring claims to retrieved passages.

    Verifies document/chunk/title/page metadata, checks conservative whitespace-normalized
    alignment for ``source_excerpt`` and optional ``evidence_span``, and runs the
    conservative lexical/numeric grounding guard from claim extraction on ``claim_text``
    against the actual retrieved passage text. This is a structural/lexical check only
    and does NOT establish semantic entailment.
    """
    by_chunk = {p["chunk_id"]: p for p in passages}
    accepted: list[ExtractedClaim] = []
    rejection_reasons: list[str] = []

    for idx, claim in enumerate(claims):
        if claim.doc_id not in selected_doc_ids:
            rejection_reasons.append(
                f"claim[{idx}] ({claim.claim_id}): doc_id {claim.doc_id!r} is outside selected documents."
            )
            continue
        source = by_chunk.get(claim.chunk_id)
        if source is None:
            rejection_reasons.append(
                f"claim[{idx}] ({claim.claim_id}): chunk_id {claim.chunk_id!r} was not retrieved."
            )
            continue
        if source["doc_id"] != claim.doc_id:
            rejection_reasons.append(
                f"claim[{idx}] ({claim.claim_id}): doc_id mismatches retrieved passage."
            )
            continue
        if source["document_title"] != claim.document_title:
            rejection_reasons.append(
                f"claim[{idx}] ({claim.claim_id}): document_title mismatches retrieved passage."
            )
            continue
        if int(source["page"]) != int(claim.page):
            rejection_reasons.append(
                f"claim[{idx}] ({claim.claim_id}): page {claim.page} mismatches retrieved passage ({source['page']})."
            )
            continue

        raw_source_text = str(source["text"])
        norm_source_text = normalize_source_excerpt(raw_source_text)
        norm_claim_excerpt = normalize_source_excerpt(claim.source_excerpt)
        if not norm_source_text or not norm_claim_excerpt:
            rejection_reasons.append(
                f"claim[{idx}] ({claim.claim_id}): source_excerpt or retrieved passage text is empty."
            )
            continue

        full_excerpt_match = norm_claim_excerpt == norm_source_text
        substring_excerpt_match = (
            len(norm_claim_excerpt) >= 8 and norm_claim_excerpt in norm_source_text
        )
        if not (full_excerpt_match or substring_excerpt_match):
            rejection_reasons.append(
                f"claim[{idx}] ({claim.claim_id}): source_excerpt does not match retrieved passage text."
            )
            continue

        if claim.evidence_span is not None:
            norm_span = normalize_source_excerpt(claim.evidence_span).lower().strip(" \"'`")
            if (
                len(norm_span) < 3
                or _TOKEN_RE.search(norm_span) is None
                or norm_span not in norm_source_text.lower()
                or norm_span not in norm_claim_excerpt.lower()
            ):
                rejection_reasons.append(
                    f"claim[{idx}] ({claim.claim_id}): evidence_span is not aligned with retrieved passage text."
                )
                continue

        is_grounded, grounding_reason = _is_claim_supported_by_passage(
            claim_text=claim.claim_text,
            topic=claim.topic,
            passage_text=raw_source_text,
            document_title=str(source["document_title"]),
            reported_value=claim.reported_value,
            evidence_span=claim.evidence_span,
            metric=claim.metric,
            dataset=claim.dataset,
            setting=claim.setting,
            polarity=claim.polarity,
            supported_flag=True,
        )
        if not is_grounded:
            rejection_reasons.append(
                f"claim[{idx}] ({claim.claim_id}): {grounding_reason}"
            )
            continue

        # Anchor provenance fields to the authoritative retrieved passage record.
        anchored_claim = claim.model_copy(
            update={
                "doc_id": str(source["doc_id"]),
                "document_title": str(source["document_title"]),
                "chunk_id": str(source["chunk_id"]),
                "page": int(source["page"]),
                "source_excerpt": (
                    raw_source_text if full_excerpt_match else norm_claim_excerpt
                ),
            }
        )
        accepted.append(anchored_claim)

    return accepted, rejection_reasons


def _derive_verification_status(
    *,
    verified_count: int,
    rejected_count: int,
    upstream_valid: bool,
) -> tuple[str, bool, int]:
    """Derive verification_status, verification_is_valid, and effective rejected count."""
    effective_rejected = rejected_count
    if not upstream_valid and effective_rejected == 0:
        effective_rejected = 1

    overall_valid = upstream_valid and effective_rejected == 0
    if effective_rejected == 0 and verified_count == 0:
        return "not_applicable", True, 0
    if overall_valid and verified_count > 0:
        return "verified", True, 0
    if verified_count > 0 and effective_rejected > 0:
        return "partially_verified", False, effective_rejected
    return "rejected", False, max(1, effective_rejected)


def _serialize_claim(claim: ExtractedClaim) -> dict[str, Any]:
    return {
        "claim_id": claim.claim_id,
        "doc_id": claim.doc_id,
        "document_title": claim.document_title,
        "chunk_id": claim.chunk_id,
        "page": int(claim.page),
        "claim_text": claim.claim_text,
        "topic": claim.topic,
        "metric": claim.metric,
        "dataset": claim.dataset,
        "setting": claim.setting,
        "reported_value": claim.reported_value,
        "polarity": claim.polarity,
        "evidence_span": claim.evidence_span,
        "source_excerpt": claim.source_excerpt,
    }


def compare_documents(
    db: Session,
    *,
    user_id: uuid.UUID | str,
    doc_ids: Sequence[str],
    dispatcher: RetrievalDispatcher | Any,
    claim_extractor: BaseClaimExtractor,
    contradiction_detector: BaseContradictionDetector,
    verifier: CitationVerifier,
    focus_topic: str | None = None,
    top_k_per_doc: int = DEFAULT_TOP_K_PER_DOC,
    candidate_k: int | None = None,
    max_total_passages: int | None = None,
    max_candidate_pairs: int = DEFAULT_MAX_CANDIDATE_PAIRS,
) -> dict[str, Any]:
    """Execute end-to-end tenant-isolated multi-document comparison and verification."""
    try:
        resolved_user_id = parse_tenant_user_id(user_id)
    except MissingTenantContextError as exc:
        raise ComparisonValidationError(str(exc)) from exc

    cleaned_focus: str | None = None
    if focus_topic is not None:
        stripped = focus_topic.strip()
        if not stripped:
            raise ComparisonValidationError(
                "focus_topic must not be empty or whitespace-only when provided."
            )
        cleaned_focus = stripped

    retrieval_question = cleaned_focus or DEFAULT_COMPARISON_RETRIEVAL_QUERY

    try:
        balanced = retrieve_balanced_by_documents(
            retrieval_question,
            db,
            dispatcher,
            user_id=resolved_user_id,
            doc_ids=doc_ids,
            method=DEFAULT_MULTI_DOC_METHOD,
            top_k_per_doc=top_k_per_doc,
            candidate_k=candidate_k,
            max_total_passages=max_total_passages,
        )
    except MultiDocNotFoundError as exc:
        raise ComparisonNotFoundError(str(exc)) from exc
    except InvalidDocumentSelectionError as exc:
        raise ComparisonValidationError(str(exc)) from exc
    except MissingTenantContextError as exc:
        raise ComparisonValidationError(str(exc)) from exc
    except (MultiDocRetrievalError, RetrievalDispatcherError) as exc:
        logger.warning("Retrieval backend failed during multi-doc comparison: %s", exc)
        raise ComparisonBackendError(
            "Retrieval backend is temporarily unavailable."
        ) from exc

    selected_doc_ids = list(balanced["selected_doc_ids"])
    selected_set = set(selected_doc_ids)
    validated_docs = list(balanced["documents"])
    passages = list(balanced["passages"])
    per_doc_counts = dict(balanced["per_doc_counts"])

    coverage_warnings: list[str] = []
    docs_with_passages = 0
    for doc_meta in validated_docs:
        count = int(per_doc_counts.get(doc_meta["doc_id"], 0))
        if count == 0:
            coverage_warnings.append(
                f"Document '{doc_meta['title']}' ({doc_meta['doc_id']}) returned 0 retrieved "
                "passages; comparison coverage for this document is incomplete."
            )
        else:
            docs_with_passages += 1

    comparison_id = uuid.uuid4()

    # Conservative early exit when zero passages were retrieved across all documents.
    if not passages:
        documents_summary = [
            {
                "doc_id": doc_meta["doc_id"],
                "title": doc_meta["title"],
                "page_count": int(doc_meta["page_count"]),
                "is_shared": bool(doc_meta["is_shared"]),
                "retrieved_passage_count": 0,
                "extracted_claim_count": 0,
                "has_sufficient_evidence": False,
            }
            for doc_meta in validated_docs
        ]
        return {
            "comparison_id": comparison_id,
            "focus_topic": cleaned_focus,
            "selected_doc_ids": selected_doc_ids,
            "documents": documents_summary,
            "per_doc_passage_counts": per_doc_counts,
            "coverage_warnings": coverage_warnings,
            "claims": [],
            "findings": [],
            "counts": {
                "selected_document_count": len(selected_doc_ids),
                "total_passages_retrieved": 0,
                "raw_extracted_claim_count": 0,
                "extracted_claim_count": 0,
                "claim_rejection_count": 0,
                "comparable_pair_count": 0,
                "incomparable_pair_count": 0,
                "excluded_same_doc_count": 0,
                "excluded_same_chunk_count": 0,
                "insufficient_evidence_pair_count": 0,
                "skipped_over_cap_count": 0,
                "verified_finding_count": 0,
                "rejected_finding_count": 0,
                "contradiction_count": 0,
                "no_contradiction_count": 0,
                "incomparable_count": 0,
                "uncertain_count": 0,
                "insufficient_evidence_count": 0,
            },
            "abstained": True,
            "abstention_reason": "No relevant passages were retrieved from the selected documents.",
            "verification_status": "not_applicable",
            "verification_is_valid": True,
            "semantic_faithfulness_checked": False,
            "verification_limitations": VERIFICATION_LIMITATIONS_NOTE,
            "rejection_reasons": [],
        }

    # Step 3: Extract claims from retrieved passages.
    try:
        claim_result = claim_extractor.extract(
            passages,
            focus_topic=cleaned_focus,
        )
    except Exception as exc:
        raise _classify_analysis_error(exc, stage="claim_extraction") from exc

    verified_claims, claim_prov_rejections = _filter_claims_against_retrieved_passages(
        claim_result.claims,
        selected_doc_ids=selected_set,
        passages=passages,
    )
    claim_rejection_reasons = (
        list(claim_result.rejection_reasons) + claim_prov_rejections
    )
    claim_rejection_count = int(claim_result.rejected_count) + len(claim_prov_rejections)

    claims_per_doc: dict[str, int] = {did: 0 for did in selected_doc_ids}
    for claim in verified_claims:
        claims_per_doc[claim.doc_id] = claims_per_doc.get(claim.doc_id, 0) + 1

    if docs_with_passages >= 2 and sum(1 for c in claims_per_doc.values() if c > 0) < 2:
        coverage_warnings.append(
            "Grounded claims could not be extracted from at least two distinct selected documents."
        )

    documents_summary = [
        {
            "doc_id": doc_meta["doc_id"],
            "title": doc_meta["title"],
            "page_count": int(doc_meta["page_count"]),
            "is_shared": bool(doc_meta["is_shared"]),
            "retrieved_passage_count": int(per_doc_counts.get(doc_meta["doc_id"], 0)),
            "extracted_claim_count": int(claims_per_doc.get(doc_meta["doc_id"], 0)),
            "has_sufficient_evidence": int(per_doc_counts.get(doc_meta["doc_id"], 0)) > 0,
        }
        for doc_meta in validated_docs
    ]

    # Step 4 & 5: Detect contradictions and run authoritative structured citation verification.
    if not verified_claims:
        return {
            "comparison_id": comparison_id,
            "focus_topic": cleaned_focus,
            "selected_doc_ids": selected_doc_ids,
            "documents": documents_summary,
            "per_doc_passage_counts": per_doc_counts,
            "coverage_warnings": coverage_warnings,
            "claims": [],
            "findings": [],
            "counts": {
                "selected_document_count": len(selected_doc_ids),
                "total_passages_retrieved": len(passages),
                "raw_extracted_claim_count": int(claim_result.raw_claim_count),
                "extracted_claim_count": 0,
                "claim_rejection_count": claim_rejection_count,
                "comparable_pair_count": 0,
                "incomparable_pair_count": 0,
                "excluded_same_doc_count": 0,
                "excluded_same_chunk_count": 0,
                "insufficient_evidence_pair_count": 0,
                "skipped_over_cap_count": 0,
                "verified_finding_count": 0,
                "rejected_finding_count": 0,
                "contradiction_count": 0,
                "no_contradiction_count": 0,
                "incomparable_count": 0,
                "uncertain_count": 0,
                "insufficient_evidence_count": 0,
            },
            "abstained": True,
            "abstention_reason": (
                "No verifiable claims were extracted from the retrieved passages."
            ),
            "verification_status": "not_applicable",
            "verification_is_valid": True,
            "semantic_faithfulness_checked": False,
            "verification_limitations": VERIFICATION_LIMITATIONS_NOTE,
            "rejection_reasons": claim_rejection_reasons[:200],
        }

    try:
        detection_result: ContradictionAnalysisResult = contradiction_detector.detect(
            verified_claims,
            max_candidate_pairs=max_candidate_pairs,
        )
    except Exception as exc:
        raise _classify_analysis_error(exc, stage="contradiction_detection") from exc

    try:
        verification_result: StructuredCitationVerificationResult = (
            verifier.verify_contradictions(
                detection_result.findings,
                verified_claims,
            )
        )
    except CitationVerificationError as exc:
        logger.warning("CitationVerifier failed during comparison: %s", exc)
        raise ComparisonBackendError(
            "Structured citation verification failed internally."
        ) from exc

    verified_findings = list(verification_result.verified_findings)
    combined_finding_rejections = (
        int(detection_result.rejected_count)
        + int(verification_result.rejected_finding_count)
    )
    verification_status, verification_is_valid, effective_rejected_findings = (
        _derive_verification_status(
            verified_count=len(verified_findings),
            rejected_count=combined_finding_rejections,
            upstream_valid=(
                bool(detection_result.verification_is_valid)
                and bool(verification_result.is_valid)
            ),
        )
    )

    combined_rejection_reasons = (
        list(detection_result.rejection_reasons)
        + list(verification_result.rejection_reasons)
        + claim_rejection_reasons
    )[:200]

    abstained = bool(
        detection_result.abstained
        or verification_status == "rejected"
        or (len(verified_findings) == 0 and len(verified_claims) > 0)
    )
    abstention_reason: str | None = None
    if abstained:
        if verification_status == "rejected":
            abstention_reason = (
                "All comparison findings failed structured provenance verification and were withheld."
            )
        elif detection_result.comparable_pair_count == 0 and not verified_findings:
            abstention_reason = (
                "No comparable cross-document claim pairs had sufficient overlap for comparison."
            )
        else:
            abstention_reason = (
                "Insufficient verified cross-document evidence to determine contradictions."
            )

    outcome_counts = {
        "contradiction": 0,
        "no_contradiction": 0,
        "incomparable": 0,
        "uncertain": 0,
        "insufficient_evidence": 0,
    }
    serialized_findings: list[dict[str, Any]] = []
    for finding in verified_findings:
        outcome_counts[finding.outcome] += 1
        serialized_findings.append(finding.model_dump())

    return {
        "comparison_id": comparison_id,
        "focus_topic": cleaned_focus,
        "selected_doc_ids": selected_doc_ids,
        "documents": documents_summary,
        "per_doc_passage_counts": per_doc_counts,
        "coverage_warnings": coverage_warnings,
        "claims": [_serialize_claim(claim) for claim in verified_claims],
        "findings": serialized_findings,
        "counts": {
            "selected_document_count": len(selected_doc_ids),
            "total_passages_retrieved": len(passages),
            "raw_extracted_claim_count": int(claim_result.raw_claim_count),
            "extracted_claim_count": len(verified_claims),
            "claim_rejection_count": claim_rejection_count,
            "comparable_pair_count": int(detection_result.comparable_pair_count),
            "incomparable_pair_count": int(detection_result.incomparable_pair_count),
            "excluded_same_doc_count": int(detection_result.excluded_same_doc_count),
            "excluded_same_chunk_count": int(detection_result.excluded_same_chunk_count),
            "insufficient_evidence_pair_count": int(
                detection_result.insufficient_evidence_pair_count
            ),
            "skipped_over_cap_count": int(detection_result.skipped_over_cap_count),
            "verified_finding_count": len(verified_findings),
            "rejected_finding_count": effective_rejected_findings,
            "contradiction_count": outcome_counts["contradiction"],
            "no_contradiction_count": outcome_counts["no_contradiction"],
            "incomparable_count": outcome_counts["incomparable"],
            "uncertain_count": outcome_counts["uncertain"],
            "insufficient_evidence_count": outcome_counts["insufficient_evidence"],
        },
        "abstained": abstained,
        "abstention_reason": abstention_reason,
        "verification_status": verification_status,
        "verification_is_valid": verification_is_valid,
        "semantic_faithfulness_checked": False,
        "verification_limitations": VERIFICATION_LIMITATIONS_NOTE,
        "rejection_reasons": combined_rejection_reasons,
    }
