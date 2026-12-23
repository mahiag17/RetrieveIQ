"""Embedding generation, dense/BM25 retrieval, and vector storage components."""

from app.retrieval.bm25_index import BM25RetrievalError, BM25Retriever, tokenize_text
from app.retrieval.dense import DenseRetrievalError, DenseRetriever, RetrievedPassage
from app.retrieval.embedder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MODEL_NAME,
    DEFAULT_QUERY_PREFIX,
    EmbeddingError,
    EmbeddingGenerator,
)
from app.retrieval.vector_store import (
    ALLOWED_PAYLOAD_KEYS,
    DEFAULT_UPSERT_BATCH_SIZE,
    ChunkMetadata,
    IncompatibleCollectionError,
    QdrantVectorStore,
    SearchResult,
    VectorStoreError,
    chunk_id_to_point_id,
)

__all__ = [
    "ALLOWED_PAYLOAD_KEYS",
    "BM25RetrievalError",
    "BM25Retriever",
    "ChunkMetadata",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_DEVICE",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_QUERY_PREFIX",
    "DEFAULT_UPSERT_BATCH_SIZE",
    "DenseRetrievalError",
    "DenseRetriever",
    "EmbeddingError",
    "EmbeddingGenerator",
    "IncompatibleCollectionError",
    "QdrantVectorStore",
    "RetrievedPassage",
    "SearchResult",
    "VectorStoreError",
    "chunk_id_to_point_id",
    "tokenize_text",
]
