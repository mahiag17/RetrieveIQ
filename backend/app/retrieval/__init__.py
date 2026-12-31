"""Embedding generation, retrieval strategies, dispatcher, reranking, and vector storage."""

from app.retrieval.bm25_index import BM25RetrievalError, BM25Retriever, tokenize_text
from app.retrieval.dense import DenseRetrievalError, DenseRetriever, RetrievedPassage
from app.retrieval.dispatcher import (
    RetrievalDispatcher,
    RetrievalDispatcherError,
    RetrievalMethod,
    UnknownRetrievalMethodError,
)
from app.retrieval.embedder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MODEL_NAME,
    DEFAULT_QUERY_PREFIX,
    EmbeddingError,
    EmbeddingGenerator,
)
from app.retrieval.hybrid import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    HybridRetrievalError,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from app.retrieval.reranker import (
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_MAX_LENGTH,
    DEFAULT_RERANKER_MODEL_NAME,
    CrossEncoderReranker,
    RerankerConfigurationError,
    RerankingError,
)
from app.retrieval.tenant import (
    MissingTenantContextError,
    document_access_filter,
    parse_tenant_user_id,
    shared_document_filter,
)
from app.retrieval.vector_store import (
    ALLOWED_PAYLOAD_KEYS,
    DEFAULT_UPSERT_BATCH_SIZE,
    ChunkMetadata,
    IncompatibleCollectionError,
    QdrantVectorStore,
    SearchResult,
    VectorStoreError,
    build_tenant_filter,
    chunk_id_to_point_id,
)

__all__ = [
    "ALLOWED_PAYLOAD_KEYS",
    "BM25RetrievalError",
    "BM25Retriever",
    "ChunkMetadata",
    "CrossEncoderReranker",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_DEVICE",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_QUERY_PREFIX",
    "DEFAULT_RERANKER_BATCH_SIZE",
    "DEFAULT_RERANKER_MAX_LENGTH",
    "DEFAULT_RERANKER_MODEL_NAME",
    "DEFAULT_RRF_K",
    "DEFAULT_UPSERT_BATCH_SIZE",
    "DenseRetrievalError",
    "DenseRetriever",
    "EmbeddingError",
    "EmbeddingGenerator",
    "HybridRetrievalError",
    "HybridRetriever",
    "IncompatibleCollectionError",
    "MissingTenantContextError",
    "QdrantVectorStore",
    "RerankerConfigurationError",
    "RerankingError",
    "RetrievalDispatcher",
    "RetrievalDispatcherError",
    "RetrievalMethod",
    "RetrievedPassage",
    "SearchResult",
    "UnknownRetrievalMethodError",
    "VectorStoreError",
    "build_tenant_filter",
    "chunk_id_to_point_id",
    "document_access_filter",
    "parse_tenant_user_id",
    "reciprocal_rank_fusion",
    "shared_document_filter",
    "tokenize_text",
]
