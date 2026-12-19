# RetrieveIQ — Project Context

## 1. Project Description & Objectives

**RetrieveIQ** is an evidence-first research assistant designed to answer questions from uploaded research papers with **exact, verifiable page-level citations**.

### Core Objectives
- **Evidence-First Grounding:** Every generated answer must be strictly backed by retrieved passages from uploaded papers rather than ungrounded model assumptions.
- **Exact Page-Level Traceability:** Users must be able to trace every claim directly back to its source document (`doc_id`) and exact page (`page_number`).
- **Modular, Production-Oriented Foundation:** Separate API orchestration, document metadata persistence, vector retrieval, and future ingestion/frontend layers cleanly.

---

## 2. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.14 (container target: Python 3.12+) | Backend application runtime |
| **API Framework** | FastAPI | Typed REST API and OpenAPI documentation |
| **ASGI Server** | Uvicorn | Local development and container ASGI server |
| **Configuration** | Pydantic Settings & `python-dotenv` | Typed environment configuration via `.env` |
| **Relational Database** | PostgreSQL 16 (`postgres:16-alpine`) | Source of truth for application & document metadata |
| **Vector Database** | Qdrant (`qdrant/qdrant:latest`) | Vector embeddings storage and metadata-filtered similarity search |
| **Containerization** | Docker & Docker Compose | Reproducible local infrastructure and backend packaging |
| **Frontend (Planned)** | `frontend/` | Web UI for paper upload, Q&A, and citation inspection |

---

## 3. Project Folder Structure

```text
RetrieveIQ/
├── PROJECT_CONTEXT.md      # Architecture, rules, stack, and conventions
├── README.md               # Setup and local run instructions
├── docker-compose.yml      # PostgreSQL + Qdrant services with health checks & volumes
├── .env.example            # Environment variable template (safe to commit)
├── .gitignore              # Excludes secrets, venvs, caches, and OS files
├── backend/
│   ├── Dockerfile          # Container image for FastAPI backend
│   ├── requirements.txt    # Minimal backend Python dependencies
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py       # Pydantic Settings configuration loader
│   │   └── main.py         # FastAPI app factory and /health endpoint
│   └── tests/              # Automated backend tests
├── frontend/               # Future frontend application
└── docs/                   # Future architecture & API documentation
```

---

## 4. Architecture Overview

In Phase 0, RetrieveIQ establishes the core runtime and storage topology:

1. **FastAPI Backend (`backend/app/`)**
   - Serves HTTP endpoints (currently `GET /health` returning `{"status": "ok"}`).
   - Loads all runtime settings from `.env` / environment variables through `app/config.py`.
2. **PostgreSQL (`postgres` service)**
   - Serves as the **single source of truth** for structured application metadata (documents, pages, chunk records, and future user/session state).
   - Persists data in the `postgres_data` Docker volume.
3. **Qdrant (`qdrant` service)**
   - Stores dense vector embeddings along with chunk payload metadata for fast semantic retrieval.
   - Persists data in the `qdrant_data` Docker volume.

---

## 5. Non-Negotiable Project Rules

1. **Chunk Provenance Preservation:** Every chunk must preserve `chunk_id`, `doc_id`, `page_number`, and `content`.
2. **Source of Truth:** PostgreSQL is the authoritative source of truth for application metadata.
3. **Vector Storage Boundary:** Qdrant stores embeddings and associated retrieval metadata.
4. **Strict Citation Grounding:** Citations must always map back to actual document pages.
5. **Secrets Hygiene:** Never expose or commit API keys, passwords, `.env` files, or credentials.
6. **Modularity & Scalability:** Keep configuration, routing, storage clients, ingestion, and retrieval cleanly decoupled.

---

## 6. Development Conventions

- **Virtual Environment:** Use the project-local `.venv` for Python dependencies; never commit `.venv/`.
- **Configuration:** Add new environment variables to both `.env.example` (with safe placeholder values) and `backend/app/config.py`.
- **Code Style:** Use Python type annotations, concise docstrings, and small single-purpose functions.
- **Scope Discipline:** Implement only the active phase's scope; avoid speculative dependencies or premature abstractions.
- **Git Hygiene:** Keep commits focused and conventional (e.g., `chore:`, `feat:`, `fix:`, `docs:`), and verify `git status` before committing.
