# RetrieveIQ — Full PDF Ingestion Pipeline

This document describes Phase 3.3: the end-to-end ingestion pipeline that processes research paper PDFs and stores chunk provenance consistently across PostgreSQL and Qdrant.

## 1. Architecture

`backend/app/ingestion/pipeline.py` orchestrates all existing Phase 2 and Phase 3 components:

```text
PDF file
  │
  ▼
pdf_loader.load_pdf()                 ──► 1-based page dictionaries
  │
  ▼
cleaner.clean_document_pages()        ──► normalized text + conservative header/footer cleanup
  │
  ▼
chunker.chunk_pages(clean=False)      ──► deterministic chunk_id, doc_id, page, text
  │
  ▼
PostgreSQL (documents, document_chunks)  [status = 'processing']
  │
  ▼
EmbeddingGenerator.embed_documents()  ──► batched 384-dim float32 vectors (BAAI/bge-small-en-v1.5)
  │
  ▼
QdrantVectorStore.upsert_chunks()     ──► deterministic UUIDv5 points, payload={chunk_id, doc_id, page}
  │
  ▼
PostgreSQL (documents)                   [status = 'completed']
```

- **PostgreSQL** remains the single source of truth for document metadata and exact chunk text.
- **Qdrant** stores only dense vectors and minimal link metadata (`chunk_id`, `doc_id`, `page`).
- Document status transitions through `processing` → `completed` (or `failed` on error). A document is marked `completed` **only** after both PostgreSQL and Qdrant succeed.

## 2. Running Ingestion

Ensure PostgreSQL (with Alembic migrations applied) and Qdrant are running.

### Ingest all benchmark PDFs

```powershell
.\.venv\Scripts\python.exe backend\scripts\ingest_papers.py
```

By default this reads all `*.pdf` files from `backend/data/papers/` and loads `doc_id` and `title` metadata from `backend/data/benchmark.json`.

### Ingest a single PDF

```powershell
.\.venv\Scripts\python.exe backend\scripts\ingest_papers.py --file colbert.pdf
```

### Optional flags

```powershell
.\.venv\Scripts\python.exe backend\scripts\ingest_papers.py `
  --chunk-size 500 `
  --chunk-overlap 75 `
  --papers-dir backend\data\papers `
  --benchmark backend\data\benchmark.json
```

The CLI exits with code `0` when all targeted PDFs succeed and `1` if any PDF fails.

## 3. Idempotency & Stale Vector Prevention

Re-running the ingestion pipeline is safe:

- **PostgreSQL:**
  - `documents` rows are looked up by unique `doc_id` and updated in place.
  - `document_chunks` rows are matched by exact Phase 2 `chunk_id`; existing rows are updated in place and obsolete rows (for example, if chunking parameters change) are deleted inside the same transaction.
- **Qdrant:**
  - Before upserting batches for a document, `delete_by_doc_id(doc_id)` clears any stale vectors from previous runs.
  - Every chunk maps deterministically to a UUIDv5 point ID via `chunk_id_to_point_id(chunk_id)`.

## 4. Partial Failure Recovery

If extraction, cleaning, chunking, PostgreSQL persistence, embedding generation, or Qdrant upsert fails:

1. Any active PostgreSQL transaction is rolled back.
2. If a `documents` row already exists for `doc_id`, its status is updated to `failed`.
3. `IngestionError` is raised with the failing `doc_id` and pipeline `stage`.

To recover after resolving the underlying issue (e.g., restarting Qdrant or fixing a bad file), simply rerun:

```powershell
.\.venv\Scripts\python.exe backend\scripts\ingest_papers.py --file <filename.pdf>
```

Because both PostgreSQL and Qdrant operations are idempotent and stale vectors are cleared per `doc_id`, retrying safely restores a consistent `completed` state.
