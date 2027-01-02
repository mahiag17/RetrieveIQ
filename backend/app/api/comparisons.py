"""Multi-document comparison REST API endpoints for RetrieveIQ."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.analysis.claims import BaseClaimExtractor, _redact_secrets
from app.analysis.contradictions import BaseContradictionDetector
from app.api.dependencies import (
    get_citation_verifier,
    get_claim_extractor,
    get_contradiction_detector,
    get_current_user,
    get_retrieval_dispatcher,
)
from app.api.schemas import (
    DocumentCompareRequest,
    DocumentCompareResponse,
    ErrorResponse,
    HTTPValidationErrorResponse,
    ValidationErrorDetailItem,
)
from app.citations.verifier import CitationVerifier
from app.db.models import User
from app.db.session import get_db
from app.retrieval.dispatcher import RetrievalDispatcher
from app.services.comparisons import (
    ComparisonBackendError,
    ComparisonConfigurationError,
    ComparisonNotFoundError,
    ComparisonProviderError,
    ComparisonProviderTemporaryError,
    ComparisonValidationError,
    compare_documents,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/compare",
    response_model=DocumentCompareResponse,
    status_code=status.HTTP_200_OK,
    summary="Compare 2–5 documents for agreements, contradictions, and evidence gaps",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {
            "model": ErrorResponse,
            "description": "One or more documents not found, inaccessible, or not ready.",
        },
        422: {
            "model": HTTPValidationErrorResponse,
            "description": "Invalid comparison selection or parameters.",
        },
        502: {"model": ErrorResponse, "description": "Upstream model returned malformed or unusable output."},
        503: {
            "model": ErrorResponse,
            "description": "Retrieval, database, LLM configuration, or temporary provider unavailable.",
        },
    },
)
def compare_documents_endpoint(
    payload: DocumentCompareRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    dispatcher: RetrievalDispatcher = Depends(get_retrieval_dispatcher),
    claim_extractor: BaseClaimExtractor = Depends(get_claim_extractor),
    contradiction_detector: BaseContradictionDetector = Depends(
        get_contradiction_detector
    ),
    verifier: CitationVerifier = Depends(get_citation_verifier),
) -> DocumentCompareResponse:
    """Run balanced multi-document retrieval, claim extraction, contradiction analysis, and verification."""
    try:
        result = compare_documents(
            db,
            user_id=current_user.id,
            doc_ids=payload.doc_ids,
            dispatcher=dispatcher,
            claim_extractor=claim_extractor,
            contradiction_detector=contradiction_detector,
            verifier=verifier,
            focus_topic=payload.focus_topic,
            top_k_per_doc=payload.top_k_per_doc,
            candidate_k=payload.candidate_k,
            max_total_passages=payload.max_total_passages,
            max_candidate_pairs=payload.max_candidate_pairs,
        )
    except ComparisonValidationError as exc:
        safe_message = (
            _redact_secrets(str(exc)).strip()
            or "Invalid comparison selection or parameters."
        )
        validation_payload = HTTPValidationErrorResponse(
            detail=[
                ValidationErrorDetailItem(
                    loc=["body"],
                    msg=safe_message,
                    type="value_error",
                )
            ]
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=validation_payload.model_dump(exclude_none=True)["detail"],
        ) from exc
    except ComparisonNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (
        ComparisonConfigurationError,
        ComparisonProviderTemporaryError,
        ComparisonBackendError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ComparisonProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return DocumentCompareResponse(**result)
