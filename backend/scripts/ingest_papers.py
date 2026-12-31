"""CLI script to ingest RetrieveIQ research paper PDFs into PostgreSQL and Qdrant."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.session import SessionLocal  # noqa: E402
from app.ingestion.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE  # noqa: E402
from app.ingestion.pipeline import (  # noqa: E402
    STATUS_FAILED,
    IngestionError,
    IngestionResult,
    IngestionSummary,
    ingest_pdf,
    load_benchmark_metadata,
)
from app.retrieval.embedder import EmbeddingGenerator  # noqa: E402
from app.retrieval.vector_store import QdrantVectorStore  # noqa: E402

DEFAULT_PAPERS_DIR = BACKEND_DIR / "data" / "papers"
DEFAULT_BENCHMARK_JSON = BACKEND_DIR / "data" / "benchmark.json"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest research paper PDFs into PostgreSQL and Qdrant."
    )
    parser.add_argument(
        "--file",
        dest="filename",
        default=None,
        help="Optional PDF filename inside --papers-dir (e.g. colbert.pdf) to ingest only one paper.",
    )
    parser.add_argument(
        "--papers-dir",
        type=Path,
        default=DEFAULT_PAPERS_DIR,
        help=f"Directory containing PDFs (default: {DEFAULT_PAPERS_DIR}).",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_JSON,
        help=f"Path to benchmark.json for document metadata (default: {DEFAULT_BENCHMARK_JSON}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in characters (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Chunk overlap in characters (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    return parser


def _resolve_target_pdfs(papers_dir: Path, filename: str | None) -> list[Path]:
    if not papers_dir.exists() or not papers_dir.is_dir():
        raise FileNotFoundError(f"Papers directory not found: {papers_dir}")

    if filename is not None:
        candidate = Path(filename)
        pdf_path = candidate if candidate.is_absolute() else papers_dir / candidate
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        return [pdf_path]

    pdf_paths = sorted(papers_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {papers_dir}")
    return pdf_paths


def main(argv: list[str] | None = None) -> int:
    """Run ingestion for one or all PDFs and return 0 on success, 1 on failure."""
    args = _build_parser().parse_args(argv)

    try:
        target_pdfs = _resolve_target_pdfs(args.papers_dir, args.filename)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    metadata_map = load_benchmark_metadata(args.benchmark)
    embedder = EmbeddingGenerator()
    vector_store = QdrantVectorStore()
    summary = IngestionSummary()

    print(f"=== RetrieveIQ Ingestion Started ({len(target_pdfs)} PDF(s)) ===")
    for idx, pdf_path in enumerate(target_pdfs, start=1):
        meta = metadata_map.get(pdf_path.name, {})
        doc_id = str(meta.get("doc_id") or pdf_path.stem)
        title = str(meta.get("title") or pdf_path.stem)
        print(f"[{idx}/{len(target_pdfs)}] Processing '{pdf_path.name}' (doc_id={doc_id})...")

        with SessionLocal() as db_session:
            try:
                result = ingest_pdf(
                    pdf_path=pdf_path,
                    doc_id=doc_id,
                    db_session=db_session,
                    embedder=embedder,
                    vector_store=vector_store,
                    title=title,
                    chunk_size=args.chunk_size,
                    chunk_overlap=args.chunk_overlap,
                    is_shared=True,
                )
                print(
                    f"    OK | pages={result.pages_extracted} "
                    f"chunks={result.chunks_created} "
                    f"embeddings={result.embeddings_generated} "
                    f"vectors={result.vectors_upserted}"
                )
            except IngestionError as exc:
                result = IngestionResult(
                    doc_id=doc_id,
                    filename=pdf_path.name,
                    status=STATUS_FAILED,
                    error=str(exc),
                )
                print(f"    FAILED [{exc.stage}] | {exc}", file=sys.stderr)
            except Exception as exc:
                result = IngestionResult(
                    doc_id=doc_id,
                    filename=pdf_path.name,
                    status=STATUS_FAILED,
                    error=str(exc),
                )
                print(f"    FAILED | {exc}", file=sys.stderr)

        summary.record(result)

    print("\n=== RetrieveIQ Ingestion Summary ===")
    print(f"PDFs processed:       {summary.total_pdfs} (succeeded={summary.succeeded}, failed={summary.failed})")
    print(f"Pages extracted:      {summary.total_pages}")
    print(f"Chunks created:       {summary.total_chunks}")
    print(f"Embeddings generated: {summary.total_embeddings}")
    print(f"Vectors upserted:     {summary.total_vectors}")

    if summary.failed > 0:
        print("\nFailed PDFs:", file=sys.stderr)
        for item in summary.results:
            if item.status == STATUS_FAILED:
                print(f"  - {item.filename} ({item.doc_id}): {item.error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
