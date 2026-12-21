"""Document ingestion modules for RetrieveIQ."""

from app.ingestion.chunker import (
    ChunkContent,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_pages,
    generate_chunk_id,
)
from app.ingestion.cleaner import (
    clean_document_pages,
    clean_page_text,
    detect_repeated_headers_footers,
)
from app.ingestion.pdf_loader import PDFLoadError, PageContent, load_pdf
from app.ingestion.pipeline import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    IngestionError,
    IngestionResult,
    IngestionSummary,
    ingest_pdf,
    load_benchmark_metadata,
)

__all__ = [
    "ChunkContent",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "IngestionError",
    "IngestionResult",
    "IngestionSummary",
    "PDFLoadError",
    "PageContent",
    "STATUS_COMPLETED",
    "STATUS_FAILED",
    "STATUS_PENDING",
    "STATUS_PROCESSING",
    "chunk_pages",
    "clean_document_pages",
    "clean_page_text",
    "detect_repeated_headers_footers",
    "generate_chunk_id",
    "ingest_pdf",
    "load_benchmark_metadata",
    "load_pdf",
]
