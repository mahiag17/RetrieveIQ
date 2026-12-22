# RetrieveIQ

An evidence-first research assistant that answers questions from uploaded research papers with exact page-level citations.

> **Current Status:** Phase 0 — Project foundation, environment setup, Dockerized PostgreSQL & Qdrant, and FastAPI `/health` endpoint.

## Prerequisites

- Python 3.12+ (verified on Python 3.14)
- Docker & Docker Compose
- Git

## Quick Start

### 1. Configure Environment Variables

Copy `.env.example` to `.env` if it does not already exist:

```powershell
Copy-Item .env.example .env
```

### 2. Set Up Python Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

### 3. Start PostgreSQL and Qdrant

```powershell
docker compose config
docker compose up -d
docker compose ps
```

### 4. Apply Database Migrations

```powershell
.\.venv\Scripts\alembic.exe -c backend\alembic.ini upgrade head
```

### 5. Run the FastAPI Backend

```powershell
cd backend
..\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify the health endpoint:

```powershell
curl.exe http://localhost:8000/health
# {"status":"ok"}
```

## Project Documentation

- [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md) — Architecture details, technology stack, and project rules.
- [docs/benchmark_corpus.md](./docs/benchmark_corpus.md) — Phase 1 research paper benchmark corpus and validation.
- [docs/database_schema.md](./docs/database_schema.md) — PostgreSQL schema overview and Alembic migration guide.
- [docs/embeddings_and_vector_store.md](./docs/embeddings_and_vector_store.md) — BGE embeddings and Qdrant vector store guide.
- [docs/ingestion_pipeline.md](./docs/ingestion_pipeline.md) — Full PDF ingestion pipeline, CLI usage, and recovery guide.
- [docs/first_end_to_end_answer.md](./docs/first_end_to_end_answer.md) — Phase 4 dense retrieval, Gemini QA, and `POST /chat` usage guide.
