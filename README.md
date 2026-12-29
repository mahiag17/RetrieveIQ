# RetrieveIQ

An evidence-first, full-stack AI research paper assistant that answers questions over uploaded PDF papers with **verifiable page-level citations**, **strict provenance checks**, and **explicit insufficient-evidence abstention**.

---

## 1. Project Overview

**RetrieveIQ** helps researchers, engineers, and students query collections of technical PDFs without guessing where claims originate or trusting ungrounded LLM answers.

### The Problem It Solves
Standard LLM Q&A workflows and naive vector RAG pipelines often suffer from three failure modes when working with scientific literature:
1. **Unverified or fabricated citations:** Models invent paper references, shift page numbers, or cite chunks that were never supplied.
2. **Insufficient single-pass retrieval:** Technical terminology (e.g., model hyperparameters, equation terms) and paraphrased conceptual queries fail under dense-only or keyword-only search alone.
3. **Forced answering on missing evidence:** Instead of abstaining when the indexed corpus lacks an answer, standard prompts speculate.

### How Users Interact with Research Papers
- **Upload & Index (`/documents`):** Upload research PDFs, track background ingestion status (`pending → processing → completed | failed`), inspect failure diagnostics, and delete managed uploads along with their chunks and Qdrant vectors.
- **Ask & Verify (`/chat`):** Ask questions across all indexed papers or scope retrieval to a single paper. Responses include inline clickable citation markers (`[1]`, `[2]`), expandable citation cards, and a slide-over/side Citation Inspector displaying the exact paper title, 1-based page number, `doc_id`, `chunk_id`, and verbatim supporting excerpt.
- **Evaluate (`/evaluations` & `/evaluations/:runId`):** Inspect stored Phase 6 retrieval benchmarks and Phase 7 agent-vs-baseline evaluation runs with interactive comparison tables, Recharts visualizations, and paginated per-question diagnostics.

---

## 2. Key Features

- **Multi-PDF Upload & Lifecycle Management:** Multipart PDF upload (`HTTP 202 Accepted`) with file extension, MIME, magic-byte (`%PDF-`), page-count, and size validation, automatic status polling, and cascading PostgreSQL/Qdrant cleanup.
- **Page-Aware Document Chunking:** Per-page extraction using PyMuPDF, conservative repeated header/footer cleaning, line-break hyphenation repair, and deterministic character chunking (`500` chars, `75` overlap) that never merges text across page boundaries.
- **BM25 & Dense Vector Retrieval:** Independent lexical search (`BM25Retriever` via `rank-bm25`) and semantic similarity search (`DenseRetriever` via `BAAI/bge-small-en-v1.5` 384-dim embeddings in Qdrant).
- **Hybrid Retrieval via Reciprocal Rank Fusion (RRF):** Combines BM25 and dense candidate pools (`candidate_k=20`, `rrf_k=60`) deduplicated by `chunk_id`.
- **Cross-Encoder Reranking:** Rescores fused `(question, passage)` candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`.
- **LangGraph Agentic RAG Pipeline:** Stateful `StateGraph` orchestrating retrieval, evidence grading, query rewriting, bounded retries, grounded generation, and citation verification.
- **Evidence Grading & Query Rewriting:** LLM grader classifies retrieved passages as `sufficient` or `insufficient` and returns approved chunk IDs; insufficient passes trigger query rewriting with normalized deduplication against prior attempts.
- **Retry Limits & Abstention:** Configurable retry budget (`max_retries=2` by default) and fail-closed abstention (`"Insufficient verified evidence..."`) when evidence remains insufficient or citation provenance fails.
- **Gemini-Powered Answer Generation:** Uses Google Gemini (`gemini-2.5-flash` via `google-genai`) prompted strictly from accepted passages.
- **Citation Verification & Page-Level Traceability:** `CitationVerifier` validates `[N]` markers against supplied passages and the session's `retrieved_chunk_pool`, stripping out-of-range references and preserving `doc_id`, `chunk_id`, `page`, and excerpt text in PostgreSQL.
- **Persistent Conversation History:** Multi-turn PostgreSQL conversation and message persistence with URL query state (`?conversation=<id>`) surviving browser refreshes.
- **Evaluation Dashboard:** Read-only `/evaluations` and `/evaluations/:runId` views rendering Phase 6 retrieval comparisons, Phase 7 pipeline/paired metrics, Recharts charts, and filterable per-question inspection.

---

## 3. System Architecture

1. **Frontend (`frontend/`)** serves a React + TypeScript SPA on Vite (`:5173`), routing `/api/*` requests to the FastAPI backend (`:8000`) via Vite's dev proxy.
2. **Document Ingestion** validates uploaded PDFs synchronously, saves a `pending` row in PostgreSQL, and runs background extraction, cleaning, chunking, embedding (`BAAI/bge-small-en-v1.5`), and Qdrant vector upsert using an independent SQLAlchemy session. PostgreSQL stores authoritative chunk text; Qdrant stores only 384-dim vectors and minimal `{chunk_id, doc_id, page}` payload links.
3. **Agentic Q&A (`POST /conversations/{id}/messages`)** persists the user message, invokes the LangGraph workflow (`hybrid_rerank` retrieval → Gemini evidence grading → optional query rewrite/retry → Gemini answer generation → `CitationVerifier`), and persists the assistant reply plus numbered `Citation` records.

```mermaid
flowchart LR
    User["User Browser (React + Vite :5173)"] -->|"/api proxy"| API["FastAPI Backend (:8000)"]

    subgraph Ingestion["Async PDF Ingestion"]
        API -->|"POST /documents (202)"| Validate["PDF Validation & PyMuPDF"]
        Validate --> CleanChunk["Cleaner & Page-Aware Chunker"]
        CleanChunk --> PGDoc[("PostgreSQL: documents & document_chunks")]
        CleanChunk --> Embed["BGE-small-en-v1.5 (384-dim)"]
        Embed --> Qdrant[("Qdrant Vector Store")]
    end

    subgraph Agent["LangGraph Research Agent"]
        API -->|"POST /conversations/{id}/messages"| Retrieve["RetrievalDispatcher (BM25 + Dense -> RRF -> Cross-Encoder)"]
        Retrieve <--> PGDoc
        Retrieve <--> Qdrant
        Retrieve --> Grader["Evidence Grader (Gemini)"]
        Grader -->|"insufficient & retries left"| Rewriter["Query Rewriter (Gemini)"]
        Rewriter --> Retrieve
        Grader -->|"insufficient & budget exhausted"| Abstain["Abstain Safely"]
        Grader -->|"sufficient"| Gen["Grounded Answer Generator (Gemini)"]
        Gen --> Verify["CitationVerifier (Provenance & Page Check)"]
        Verify --> PGChat[("PostgreSQL: conversations, messages, citations")]
        Abstain --> PGChat
    end

    API <-->|"GET /evaluations*"| PGEval[("PostgreSQL: evaluation_runs")]
```

---

## 4. Technology Stack

| Layer | Technologies Verified in Repository |
| :--- | :--- |
| **Frontend** | React 19, TypeScript, Vite 8, Tailwind CSS v4 (`@tailwindcss/vite`), React Router v7, Recharts 3, Lucide React, Vitest, React Testing Library |
| **Backend** | Python 3.12+ (developed/verified on Python 3.14), FastAPI, Uvicorn, Pydantic Settings, SQLAlchemy 2.0, Alembic, `pymupdf`, `pypdf`, `python-multipart` |
| **Databases** | PostgreSQL 16 (`postgres:16-alpine`, `psycopg`), Qdrant (`qdrant/qdrant:latest`, `qdrant-client`) |
| **AI & RAG** | Google Gemini API (`google-genai`, `gemini-2.5-flash`), BM25 (`rank-bm25`), BGE Embeddings (`BAAI/bge-small-en-v1.5` via `sentence-transformers`), Reciprocal Rank Fusion (`k=60`), Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), LangGraph (`langgraph`) |

---

## 5. Project Structure

```text
RetrieveIQ/
├── PROJECT_CONTEXT.md                  # Core architecture rules and conventions
├── README.md                           # Full project guide
├── docker-compose.yml                  # PostgreSQL 16 & Qdrant services with health checks
├── .env.example                        # Root environment variable template
├── backend/
│   ├── alembic.ini                     # Alembic configuration
│   ├── alembic/versions/               # PostgreSQL schema migrations (3 revisions)
│   ├── requirements.txt                # Python dependencies
│   ├── Dockerfile                      # Backend container build
│   ├── app/
│   │   ├── main.py                     # FastAPI app factory, /health, router registration
│   │   ├── config.py                   # Pydantic Settings loader (.env)
│   │   ├── agent/                      # LangGraph state, graph, nodes, grader, rewriter, prompts
│   │   ├── api/                        # Routers: documents, conversations, evaluations, chat, schemas, dependencies
│   │   ├── citations/                  # CitationVerifier provenance engine
│   │   ├── db/                         # SQLAlchemy base, session management, 7 ORM models
│   │   ├── evaluation/                 # metrics.py, qrels.py, Phase 6 runner.py, Phase 7 agent_eval.py
│   │   ├── ingestion/                  # pdf_loader.py, cleaner.py, chunker.py, pipeline.py
│   │   ├── llm/                        # BaseLLM, GeminiClient (google-genai), prompts, citation parsing
│   │   ├── retrieval/                  # bm25_index.py, dense.py, embedder.py, vector_store.py, hybrid.py, reranker.py, dispatcher.py
│   │   └── services/                   # documents.py, conversations.py, evaluations.py
│   ├── data/
│   │   ├── papers/                     # 9 benchmark arXiv PDFs
│   │   ├── benchmark.json              # 52 benchmark questions (45 answerable, 7 unanswerable)
│   │   ├── benchmark.schema.json       # JSON Schema Draft 2020-12 validator
│   │   └── benchmark_qrels.json        # 71 manually audited relevant chunk judgments
│   ├── scripts/                        # validate_benchmark.py, run_eval.py, run_agent_eval.py
│   └── tests/                          # 25+ unittest suites covering ingestion, retrieval, agent, DB, API
├── frontend/
│   ├── package.json                    # Frontend dependencies and npm scripts
│   ├── vite.config.ts                  # Vite configuration & /api -> :8000 dev proxy
│   ├── .env.example                    # VITE_API_BASE_URL and VITE_BACKEND_URL template
│   └── src/
│       ├── App.tsx                     # Lazy-loaded routes (/, /chat, /documents, /evaluations, /evaluations/:runId)
│       ├── components/                 # layout/, ui/, chat/, evaluations/ (Phase 6/7 charts & per-question views)
│       ├── hooks/                      # useBackendHealth.ts, useDocumentStatusPolling.ts
│       ├── pages/                      # ChatPage.tsx, UploadPage.tsx, EvaluationsPage.tsx, EvaluationDetailPage.tsx
│       ├── services/                   # apiClient.ts + document, conversation, evaluation, health services
│       └── types/                      # Shared TypeScript interfaces matching FastAPI schemas
└── docs/                               # Schema, RAG, API reference, and Phase 6/7 evaluation reports
```

---

## 6. Prerequisites

- **Python:** 3.12 or higher (verified on Python 3.14)
- **Node.js & npm:** Verified on Node.js v24.14.0 and npm 11.9.0
- **Docker & Docker Compose:** Required for containerized PostgreSQL 16 and Qdrant
- **Google Gemini API Key:** Required for answer generation, evidence grading, and query rewriting (`GEMINI_API_KEY`)

---

## 7. Installation and Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/mahiag17/RetrieveIQ.git
cd RetrieveIQ
```

### 2. Create and Activate the Python Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Backend Dependencies

```powershell
pip install -r backend\requirements.txt
```

### 4. Install Frontend Dependencies

```powershell
cd frontend
npm install
cd ..
```

### 5. Configure Environment Variables

Create `.env` in the repository root (and optionally `frontend/.env`) from the provided templates:

```powershell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
```

Edit `.env` to set your `GEMINI_API_KEY` and adjust `POSTGRES_PORT` / `POSTGRES_PASSWORD` if needed (default `.env.example` uses port `5432`; adjust to match your local PostgreSQL container port).

### 6. Start PostgreSQL and Qdrant with Docker

```powershell
docker compose up -d
docker compose ps
```

Wait until both `retrieveiq-postgres` and `retrieveiq-qdrant` report `healthy`.

### 7. Run Alembic Database Migrations

```powershell
.\.venv\Scripts\alembic.exe -c backend\alembic.ini upgrade head
```

---

## 8. Running the Application

Open two terminals from the repository root (`RetrieveIQ/`).

### Terminal 1 — Start the FastAPI Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
```

Verify backend health and API docs:
- **Backend Health Endpoint:** http://localhost:8000/health → `{"status":"ok"}`
- **Swagger UI Documentation:** http://localhost:8000/docs
- **OpenAPI Schema:** http://localhost:8000/openapi.json

### Terminal 2 — Start the React Frontend

```powershell
cd frontend
npm run dev
```

- **Frontend URL:** http://localhost:5173
- **Application Routes:** `/chat` (default `/` redirect), `/documents`, `/evaluations`, `/evaluations/:runId`

---

## 9. API Documentation

Interactive Swagger docs are served at `/docs`. For complete request/response schemas, see [docs/api_reference.md](./docs/api_reference.md) and [docs/evaluations_api.md](./docs/evaluations_api.md).

### Health & Legacy Single-Turn QA

| Method | Path | Success Status | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | `200 OK` | Returns `{"status": "ok"}`. |
| `POST` | `/chat` | `200 OK` | Legacy single-turn dense retrieval + Gemini QA endpoint returning verified citations and retrieved passages. |

### Document Management (`/documents`)

| Method | Path | Success Status | Description |
| :--- | :--- | :---: | :--- |
| `POST` | `/documents` | `202 Accepted` | Multipart upload (`file`, optional `doc_id`, `title`). Validates PDF bytes, persists `pending` record with page count, and queues background ingestion. |
| `GET` | `/documents` | `200 OK` | Paginated document list (`limit` 1–100, `offset >= 0`, optional `status` filter). |
| `GET` | `/documents/{doc_id}` | `200 OK` | Full document metadata including `file_path`, `chunk_count`, and persisted `error_message` on failure. |
| `GET` | `/documents/{doc_id}/status` | `200 OK` | Lightweight ingestion status polling payload (`status`, `page_count`, `chunk_count`, `error_message`). |
| `DELETE` | `/documents/{doc_id}` | `200 OK` | Deletes Qdrant vectors, PostgreSQL `Document` + cascaded chunks, and managed uploaded PDF files (returns `409 Conflict` while `processing`). |

### Conversations & Agentic Chat (`/conversations`)

| Method | Path | Success Status | Description |
| :--- | :--- | :---: | :--- |
| `POST` | `/conversations` | `201 Created` | Creates a new conversation (optional `title`). |
| `GET` | `/conversations` | `200 OK` | Paginated conversation list ordered by `updated_at DESC`. |
| `GET` | `/conversations/{conversation_id}` | `200 OK` | Returns metadata and `message_count` for a conversation. |
| `DELETE` | `/conversations/{conversation_id}` | `200 OK` | Deletes the conversation and cascades its messages and citations. |
| `GET` | `/conversations/{conversation_id}/messages` | `200 OK` | Chronological paginated message history (`limit` 1–200, `offset >= 0`) with ordered citations and chunk `excerpt` text. |
| `GET` | `/conversations/{conversation_id}/messages/{message_id}` | `200 OK` | Fetches a single message and its verified citations. |
| `POST` | `/conversations/{conversation_id}/messages` | `201 Created` | Persists the user message (`role: "user"`, `content`, optional `top_k`, `candidate_k`, `doc_id`, `max_retries`), runs the LangGraph agent + `CitationVerifier`, and stores the assistant response and numbered citations. |

### Evaluations (`/evaluations`, Read-Only)

Mutating requests (`POST`, `PUT`, `PATCH`, `DELETE`) return `405 Method Not Allowed`.

| Method | Path | Success Status | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/evaluations` | `200 OK` | Paginated list of evaluation runs (`limit` 1–100, `offset >= 0`, optional `status`) without large per-question payloads. |
| `GET` | `/evaluations/{run_id}` | `200 OK` | Full stored evaluation run including raw `config` and verbatim `metrics`. |
| `GET` | `/evaluations/{run_id}/summary` | `200 OK` | Normalized Phase 6 (`methods`) or Phase 7 (`pipelines`, `paired_comparison`) summary without `per_question` arrays. |
| `GET` | `/evaluations/{run_id}/questions` | `200 OK` | Paginated, filterable (`pipeline`, `method`, `is_answerable`) per-question records, or `available: false` when absent. |

---

## 10. RAG Pipeline

### Ingestion (`backend/app/ingestion/`)
1. **PDF Extraction (`pdf_loader.py`):** Uses PyMuPDF to extract text strictly per 1-based physical PDF page.
2. **Text Cleaning (`cleaner.py`):** Normalizes whitespace/blank lines, fixes cross-line hyphenation (e.g., `retriev-\nal` → `retrieval`), preserves mathematical/technical notation, and conservatively removes repeated headers/footers across pages.
3. **Page-Aware Chunking (`chunker.py`):** Splits each cleaned page independently (`chunk_size=500`, `chunk_overlap=75` chars) preferring paragraph and sentence boundaries, generating deterministic `chunk_id` values (`{doc_id}_p{page:04d}_c{idx:04d}_{sha256_prefix}`).
4. **PostgreSQL & Qdrant Indexing (`pipeline.py`, `embedder.py`, `vector_store.py`):** Persists document metadata and authoritative chunk text in PostgreSQL (`documents`, `document_chunks`), computes normalized 384-dim `BAAI/bge-small-en-v1.5` float32 document embeddings, and upserts deterministic UUIDv5 points into Qdrant (`chunk_id`, `doc_id`, `page`). Failures roll back and clean up partial chunks/vectors while persisting `Document.error_message`.

### Retrieval & Reranking (`backend/app/retrieval/`)
`RetrievalDispatcher` exposes four interchangeable strategies (`bm25`, `dense`, `hybrid`, `hybrid_rerank`), all supporting optional `doc_id` filtering and hydrating passage text directly from PostgreSQL:
- **`bm25`:** Tokenized lexical search over PostgreSQL chunks via `BM25Retriever` (`rank-bm25`).
- **`dense`:** Query embedding prefixed with `"Represent this sentence for searching relevant passages: "` (`BAAI/bge-small-en-v1.5`) searched against Qdrant.
- **`hybrid`:** Independently retrieves `candidate_k=20` from BM25 and dense search, then merges via RRF (`score = sum(1 / (60 + rank_r))`).
- **`hybrid_rerank`:** Passes `hybrid` candidates to `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to produce the final `top_k` ranking.

---

## 11. Agent Workflow

Implemented in `backend/app/agent/` using LangGraph `StateGraph`:

1. **`retrieve` node:** Executes `RetrievalDispatcher.retrieve(method="hybrid_rerank")` for `current_query`, updates `current_passages`, and accumulates all seen passages into `retrieved_chunk_pool`.
2. **`grade_evidence` node:** Calls `EvidenceGrader` (Gemini structured JSON output) to judge whether `current_passages` contain `sufficient` or `insufficient` evidence for `original_question`, selecting `accepted_passages` strictly by verified chunk ID. No hard-coded score threshold is used for semantic sufficiency, and grading failures never silently pass as sufficient.
3. **Conditional routing (`route_after_grading`):**
   - If `evidence_grade == "sufficient"` and `accepted_passages` is non-empty → **`generate`**.
   - Else if `retry_count < max_retries` (default `max_retries=2`) → **`rewrite_query`**.
   - Else → **`abstain`**.
4. **`rewrite_query` node:** Generates an alternative search query from `original_question`, `query_history`, and `grade_reason`, incrementing `retry_count`. Normalized duplicate queries terminate early via **`abstain`**.
5. **`generate` → `verify_citations`:** Generates a grounded answer solely from `accepted_passages` (preserving `original_question` + bounded recent conversation context) and runs `CitationVerifier` before completing.

---

## 12. Citation System

`CitationVerifier` (`backend/app/citations/verifier.py`) enforces strict retrieval provenance on both agentic and non-agent answers:
- Extracts inline bracket references (`[1]`, `[2]`, `[1, 2]`) and maps them strictly to the positional indices of `supplied_passages`.
- Verifies that every cited `chunk_id` exists in the current query's `retrieved_chunk_pool` and matches its original `doc_id`, `document_title`, and 1-based `page`.
- Strips invalid, out-of-range, or metadata-mismatched references and deduplicates valid citations while preserving order of appearance.
- Flags non-abstention answers with zero valid citations (`uncited_answer_flagged`) and forces `abstained_by_verifier` abstention when `fail_on_uncited=True`.
- Explicitly tracks `provenance_valid` separately from semantic faithfulness (`semantic_faithfulness_checked: False`).
- Persists numbered citations in PostgreSQL (`citations.citation_number`, unique per `(message_id, citation_number)`) and serves supporting `excerpt` text from `DocumentChunk.text` in conversation API responses.

---

## 13. Evaluation and Metrics

RetrieveIQ includes an internal **9-paper, 2,008-chunk benchmark** (`backend/data/papers/`) with **52 verified questions** (`45` answerable across `71` manually audited chunk relevance judgments in `benchmark_qrels.json`, plus `7` unanswerable questions).

### Phase 6 — Retrieval Method Evaluation
Evaluates `bm25`, `dense`, `hybrid`, and `hybrid_rerank` offline (zero Gemini calls, `top_k=10`, `candidate_k=20`, `repetitions=3`, warm-up isolated) in `backend/app/evaluation/runner.py`. Recorded baseline run `phase6_baseline` (`89074588-26e0-433a-81e7-2f5729ded78e`, see [docs/evaluation_report.md](./docs/evaluation_report.md)):

| Method | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR@10 | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.6426 | 0.7426 | 0.7556 | 0.8667 | 0.6203 | 19.83 | 28.54 |
| `dense` | 0.6481 | 0.7704 | 0.7556 | 0.8889 | 0.5702 | 46.56 | 69.26 |
| `hybrid` | 0.6852 | 0.7185 | 0.8000 | 0.8444 | 0.6289 | 59.17 | 81.58 |
| `hybrid_rerank` | **0.7481** | **0.8333** | **0.8222** | **0.9556** | **0.6331** | 590.96 | 904.97 |

### Phase 7 — Agent vs. No-Agent Evaluation
Compares single-pass `hybrid_rerank` (`no_agent`) against the LangGraph agent (`agent`, `max_retries=2`, `gemini-2.5-flash`) across all `52` questions (`backend/app/evaluation/agent_eval.py`). Recorded completed run `phase7_agent_vs_baseline_retry1` (`e3fc848a-7be7-47c3-a09f-e985631a8386`, `52/52` successful, see [docs/agent_evaluation_report.md](./docs/agent_evaluation_report.md)):

| Metric | No-Agent (`no_agent`) | Agent (`agent`) |
| :--- | :---: | :---: |
| Recall@10 (final attempt) | 0.8333 | **0.8444** |
| Full-Pool Recall (all attempts) | — | **0.8667** |
| MRR@10 | **0.6331** | 0.6206 |
| Answer Token F1 (all / answered only) | 0.4673 / 0.4779 | **0.4682 / 0.5016** |
| Valid Citation Rate (provenance) | 1.0000 | 1.0000 |
| Citation Page Precision | 0.6752 | **0.8358** |
| Citation Qrels Chunk Precision | 0.4701 | **0.7463** |
| Unanswerable Abstention Rate (`7/7`) | 1.0000 | 1.0000 |
| Abstention F1 / Accuracy | **0.9333 / 0.9808** | 0.8235 / 0.9423 |
| Avg / P95 Latency (ms) | **3716.59 / 6366.77** | 9313.13 / 18774.19 |
| Avg Gemini Calls / Query | **1.08** | 2.85 |

---

## 14. Testing

### Backend Tests (`unittest`)

Backend unit and API tests use Python's standard `unittest` runner inside `.venv`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -p "test_*.py"
```

Validate the Phase 1 benchmark corpus and schema:

```powershell
.\.venv\Scripts\python.exe backend\scripts\validate_benchmark.py
```

### Frontend Tests, Lint, and Build

```powershell
cd frontend
npm run test     # Vitest + React Testing Library
npm run lint     # ESLint
npm run build    # TypeScript check (tsc -b) + Vite production build
```

---

## 15. Known Limitations and Future Improvements

### Current Codebase Limitations
- **Guest-User Authentication Placeholder:** Database ownership foreign keys (`Conversation.user_id`) exist, but API endpoints currently scope requests to a shared guest account (`guest@retrieveiq.local` in `backend/app/services/conversations.py`) without login, JWT/session auth, or multi-tenant isolation.
- **In-Process Background Ingestion:** Uploaded PDFs run via FastAPI `BackgroundTasks` with an in-memory lock (`_ACTIVE_INGESTION_DOC_IDS`) rather than a distributed task queue; terminating the FastAPI process mid-ingestion leaves that job in `processing`.
- **In-Memory BM25 & CPU Model Inference:** `BM25Retriever` builds its lexical index in memory from PostgreSQL chunks, and local CPU inference for `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` yields ~590 ms steady-state latency per `hybrid_rerank` call.
- **Provenance vs. Semantic Entailment:** `CitationVerifier` verifies that cited chunk IDs and page numbers came strictly from retrieved context, not whether the generated prose semantically entails every cited sentence (LLM-as-judge evaluation is offline-only and optional).
- **Text Excerpt Inspection Only:** The UI Citation Inspector displays extracted chunk excerpts and metadata (`document_title`, `page`, `doc_id`, `chunk_id`) rather than rendering original PDF page previews.
- **Internal Benchmark Scale:** Recorded Phase 6/7 metrics evaluate a curated 9-paper, 2,008-chunk corpus with single-page audited qrels.

### Planned Improvements
- User authentication (JWT/OAuth + password hashing) and per-user document/conversation access control.
- Dedicated background worker queue (e.g., Celery / ARQ / Redis) for durable document ingestion retries across restarts.
- Inline PDF page viewer synchronized to cited page numbers and highlighted excerpts.
- Incremental BM25 index updates and optional GPU inference support.
- Streaming assistant token delivery via Server-Sent Events (SSE).

---

## 16. Author

- **GitHub:** [https://github.com/mahiag17](https://github.com/mahiag17)
