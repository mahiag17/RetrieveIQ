"""FastAPI dependency providers for retrieval and LLM components."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agent.grader import BaseEvidenceGrader, GeminiEvidenceGrader
from app.agent.rewriter import BaseQueryRewriter, GeminiQueryRewriter
from app.analysis.claims import BaseClaimExtractor, GeminiClaimExtractor
from app.analysis.contradictions import (
    BaseContradictionDetector,
    GeminiContradictionDetector,
)
from app.auth.jwt import TokenConfigurationError, TokenValidationError, decode_access_token
from app.citations.verifier import CitationVerifier
from app.config import Settings, get_settings
from app.db.models import User
from app.db.session import SessionLocal, get_db
from app.llm.base import BaseLLM
from app.llm.gemini import GeminiLLM
from app.retrieval.bm25_index import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.dispatcher import RetrievalDispatcher
from app.retrieval.embedder import EmbeddingGenerator
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import QdrantVectorStore
from app.services.conversations import GUEST_USER_EMAIL, GUEST_USER_PASSWORD_HASH


@lru_cache
def _get_embedder() -> EmbeddingGenerator:
    """Return a shared lazy EmbeddingGenerator instance."""
    return EmbeddingGenerator()


def get_embedder() -> EmbeddingGenerator:
    """FastAPI dependency returning the shared EmbeddingGenerator instance."""
    return _get_embedder()


@lru_cache
def _get_vector_store() -> QdrantVectorStore:
    """Return a shared QdrantVectorStore instance."""
    return QdrantVectorStore()


def get_vector_store() -> QdrantVectorStore:
    """FastAPI dependency returning the shared QdrantVectorStore instance."""
    return _get_vector_store()


def get_db_session_factory() -> Callable[[], Session]:
    """Return the SQLAlchemy session factory for independent background tasks."""
    return SessionLocal


@lru_cache
def get_dense_retriever() -> DenseRetriever:
    """Return a shared DenseRetriever dependency."""
    return DenseRetriever(
        embedder=_get_embedder(),
        vector_store=_get_vector_store(),
    )


@lru_cache
def _get_bm25_retriever() -> BM25Retriever:
    """Return a shared BM25Retriever dependency."""
    return BM25Retriever()


@lru_cache
def _get_cross_encoder_reranker() -> CrossEncoderReranker:
    """Return a shared lazy CrossEncoderReranker dependency."""
    return CrossEncoderReranker()


@lru_cache
def get_retrieval_dispatcher() -> RetrievalDispatcher:
    """Return a shared RetrievalDispatcher reusing lazy retrieval singletons."""
    dense = get_dense_retriever()
    bm25 = _get_bm25_retriever()
    hybrid = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense)
    return RetrievalDispatcher(
        bm25_retriever=bm25,
        dense_retriever=dense,
        hybrid_retriever=hybrid,
        reranker=_get_cross_encoder_reranker(),
    )


@lru_cache
def get_llm() -> BaseLLM:
    """Return a shared GeminiLLM dependency."""
    return GeminiLLM()


@lru_cache
def get_evidence_grader() -> BaseEvidenceGrader:
    """Return a shared GeminiEvidenceGrader dependency."""
    return GeminiEvidenceGrader()


@lru_cache
def get_query_rewriter() -> BaseQueryRewriter:
    """Return a shared GeminiQueryRewriter dependency."""
    return GeminiQueryRewriter()


@lru_cache
def get_citation_verifier() -> CitationVerifier:
    """Return a shared CitationVerifier dependency."""
    return CitationVerifier()


@lru_cache
def get_claim_extractor() -> BaseClaimExtractor:
    """Return a shared GeminiClaimExtractor dependency."""
    return GeminiClaimExtractor()


@lru_cache
def get_contradiction_detector() -> BaseContradictionDetector:
    """Return a shared GeminiContradictionDetector dependency."""
    return GeminiContradictionDetector(verifier=get_citation_verifier())


_bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """Authenticate bearer JWT, verify user status & token_version, and return ``User``."""
    auth_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
        or not credentials.credentials.strip()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        token_payload = decode_access_token(credentials.credentials, settings=settings)
    except TokenConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is not configured.",
        ) from exc
    except TokenValidationError as exc:
        raise auth_error from exc

    try:
        user = db.execute(
            select(User).where(User.id == token_payload.user_id)
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while verifying authentication.",
        ) from exc

    if user is None or not user.is_active:
        raise auth_error
    if user.token_version != token_payload.token_version:
        raise auth_error
    if (
        user.email == GUEST_USER_EMAIL
        or user.role == "guest"
        or user.password_hash == GUEST_USER_PASSWORD_HASH
    ):
        raise auth_error

    return user
