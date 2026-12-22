"""FastAPI dependency providers for retrieval and LLM components."""

from __future__ import annotations

from functools import lru_cache

from app.llm.base import BaseLLM
from app.llm.gemini import GeminiLLM
from app.retrieval.dense import DenseRetriever
from app.retrieval.embedder import EmbeddingGenerator
from app.retrieval.vector_store import QdrantVectorStore


@lru_cache
def _get_embedder() -> EmbeddingGenerator:
    """Return a shared lazy EmbeddingGenerator instance."""
    return EmbeddingGenerator()


@lru_cache
def _get_vector_store() -> QdrantVectorStore:
    """Return a shared QdrantVectorStore instance."""
    return QdrantVectorStore()


@lru_cache
def get_dense_retriever() -> DenseRetriever:
    """Return a shared DenseRetriever dependency."""
    return DenseRetriever(
        embedder=_get_embedder(),
        vector_store=_get_vector_store(),
    )


@lru_cache
def get_llm() -> BaseLLM:
    """Return a shared GeminiLLM dependency."""
    return GeminiLLM()
