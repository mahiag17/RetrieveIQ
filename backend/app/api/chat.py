"""Chat endpoint providing end-to-end dense retrieval and grounded citations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_dense_retriever, get_llm
from app.api.schemas import ChatRequest, ChatResponse, CitationResponse, ErrorResponse
from app.config import get_settings
from app.db.models import User
from app.db.session import get_db
from app.llm.base import BaseLLM, LLMConfigurationError, LLMError
from app.llm.citations import validate_and_map_citations
from app.retrieval.dense import DenseRetrievalError, DenseRetriever

router = APIRouter(tags=["chat"])

NO_PASSAGES_ANSWER = (
    "Insufficient information: no relevant passages were found in the indexed "
    "research papers to answer this question."
)


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Answer a single research question with dense retrieval and citations",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        422: {"model": ErrorResponse, "description": "Invalid request payload."},
        502: {"model": ErrorResponse, "description": "Upstream language model failure."},
        503: {"model": ErrorResponse, "description": "Retrieval backend or LLM configuration unavailable."},
    },
)
def chat(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    retriever: DenseRetriever = Depends(get_dense_retriever),
    llm: BaseLLM = Depends(get_llm),
) -> ChatResponse:
    """Answer a research question using tenant-scoped dense retrieval and grounded Gemini generation."""
    settings = get_settings()
    resolved_top_k = payload.top_k if payload.top_k is not None else settings.retrieval_top_k

    try:
        passages = retriever.retrieve(
            payload.question,
            db,
            user_id=current_user.id,
            top_k=resolved_top_k,
            doc_id=payload.doc_id,
        )
    except DenseRetrievalError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval backend is temporarily unavailable.",
        ) from exc

    if not passages:
        return ChatResponse(
            question=payload.question,
            answer=NO_PASSAGES_ANSWER,
            citations=[],
            retrieved_passages=0,
        )

    try:
        raw_answer = llm.generate_answer(payload.question, passages)
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM service is not configured. Set GEMINI_API_KEY in the environment.",
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate an answer from the language model.",
        ) from exc

    cleaned_answer, verified_citations = validate_and_map_citations(raw_answer, passages)
    return ChatResponse(
        question=payload.question,
        answer=cleaned_answer,
        citations=[CitationResponse(**item) for item in verified_citations],
        retrieved_passages=len(passages),
    )
