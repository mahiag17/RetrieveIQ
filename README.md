# RetrieveIQ

An evidence-first, full-stack AI research paper assistant that answers questions from uploaded PDFs with **verifiable page-level citations**, **strict provenance checks**, and **insufficient-evidence abstention**.

---

## Overview

**RetrieveIQ** helps researchers, engineers, and students query technical PDFs without guessing where answers come from or trusting ungrounded LLM claims. Unlike standard chatbots that fabricate references or speculate on missing context, RetrieveIQ pairs hybrid retrieval and cross-encoder reranking with a LangGraph agent that grades evidence before generating an answer. Every inline citation (`[1]`, `[2]`) is verified against retrieved passages and linked to its exact document ID, 1-based page number, and supporting chunk excerpt in PostgreSQL.

---

## Key Features

- **Async PDF Management:** Upload research PDFs (`HTTP 202`), track background processing (`pending → processing → completed | failed`), and cleanly delete documents across PostgreSQL, Qdrant, and disk.
- **Page-Aware Ingestion:** Extracts text per page with PyMuPDF, cleans repeated headers/footers and line-break hyphenation, and builds deterministic chunks (`500` chars, `75` overlap) that never cross page boundaries.
- **Hybrid Retrieval & Reranking:** Combines lexical search (`BM25`) and semantic search (`BAAI/bge-small-en-v1.5` in Qdrant) via Reciprocal Rank Fusion (`k=60`), followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking.
- **LangGraph Agentic RAG:** Grades retrieved evidence with Gemini (`gemini-2.5-flash`), rewrites insufficient queries (up to `2` retries), or abstains safely instead of guessing.
- **Verified Citations & Excerpts:** Strips out-of-range references and displays clickable inline citations with document titles, page numbers, chunk IDs, and verbatim excerpts.
- **Conversation History & Evaluation Dashboard:** Persists multi-turn threads in PostgreSQL and provides an interactive React dashboard (`/evaluations`) with Phase 6/7 charts and per-question diagnostics.

---

## System Architecture

The React frontend proxies `/api/*` requests to FastAPI (`:8000`). Uploaded PDFs are processed asynchronously into PostgreSQL (source of truth for text and metadata) and Qdrant (384-dim dense vectors). Chat requests run through the LangGraph agent and `CitationVerifier` before saving replies and numbered citations.

```mermaid
flowchart LR
    User["User Browser (React + Vite :5173)"] -->|"/api proxy"| API["FastAPI Backend (:8000)"]

    subgraph Ingestion["Async PDF Ingestion"]
        API -->|"POST /documents"| Process["PyMuPDF + Cleaner + Page Chunker"]
        Process --> PG[("PostgreSQL (Metadata & Chunk Text)")]
        Process -->|"BGE-small-en-v1.5"| Qdrant[("Qdrant (384-dim Vectors)")]
    end

    subgraph Agent["LangGraph Research Agent"]
        API -->|"POST /conversations/{id}/messages"| Retrieve["Hybrid Retrieval + Rerank"]
        Retrieve <--> PG
        Retrieve <--> Qdrant
        Retrieve --> Grade["Evidence Grader (Gemini)"]
        Grade -->|"insufficient (retry <= 2)"| Rewrite["Query Rewriter"]
        Rewrite --> Retrieve
        Grade -->|"no evidence left"| Abstain["Abstain Safely"]
        Grade -->|"sufficient"| Generate["Gemini Answer + CitationVerifier"]
        Generate --> PG
        Abstain --> PG
    end
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript, Vite 8, Tailwind CSS v4, React Router v7, Recharts 3, Lucide React, Vitest, React Testing Library |
| **Backend** | Python 3.12+ (verified on 3.14), FastAPI, Uvicorn, SQLAlchemy 2.0, Alembic, Pydantic Settings, PyMuPDF |
| **Databases** | PostgreSQL 16 (`postgres:16-alpine`), Qdrant (`qdrant/qdrant:latest`) |
| **AI & RAG** | Google Gemini API (`google-genai`, `gemini-2.5-flash`), BM25 (`rank-bm25`), BGE Embeddings (`BAAI/bge-small-en-v1.5`), RRF, Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), LangGraph |

---

## Project Structure

```text
RetrieveIQ/
├── PROJECT_CONTEXT.md        # Core design rules and project conventions
├── docker-compose.yml        # PostgreSQL 16 and Qdrant containers with health checks
├── .env.example              # Backend environment template
├── backend/
│   ├── alembic/              # Database schema migrations
│   ├── requirements.txt      # Python dependencies
│   ├── app/
│   │   ├── main.py           # FastAPI entrypoint and /health endpoint
│   │   ├── config.py         # Pydantic settings loaded from .env
│   │   ├── agent/            # LangGraph state, graph, grader, and rewriter
│   │   ├── api/              # REST routers (/documents, /conversations, /evaluations, /chat)
│   │   ├── citations/        # CitationVerifier provenance checks
│   │   ├── db/               # SQLAlchemy session and ORM models
│   │   ├── evaluation/       # Phase 6 & Phase 7 metrics, qrels, and runners
│   │   ├── ingestion/        # PDF extraction, cleaning, chunking, and pipeline
│   │   ├── llm/              # Gemini client, prompts, and citation mapping
│   │   ├── retrieval/        # BM25, dense, RRF hybrid, cross-encoder, dispatcher
│   │   └── services/         # Business logic for documents, chat, evaluations
│   ├── data/                 # 9 benchmark PDFs, benchmark.json, benchmark_qrels.json
│   ├── scripts/              # Benchmark validation and evaluation CLIs
│   └── tests/                # Backend unittest suites
├── frontend/
│   ├── package.json          # Frontend scripts and dependencies
│   ├── vite.config.ts        # Vite config and /api proxy to :8000
│   └── src/
│       ├── App.tsx           # Lazy-loaded routes (/chat, /documents, /evaluations)
│       ├── components/       # UI primitives, chat, citation inspector, charts
│       ├── pages/            # Page views and detail routes
│       ├── services/         # Typed API client and endpoint services
│       └── types/            # TypeScript contracts matching FastAPI schemas
└── docs/                     # API reference, schema, and evaluation reports
```

---

## Getting Started

### Prerequisites
- **Python 3.12+** (verified on Python 3.14)
- **Node.js & npm** (verified on Node v24.14.0, npm 11.9.0)
- **Docker & Docker Compose**
- **Google Gemini API Key** (`GEMINI_API_KEY`)

### Installation & Setup

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/mahiag17/RetrieveIQ.git
   cd RetrieveIQ
   ```

2. **Create a Python virtual environment and install backend dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend\requirements.txt
   ```

3. **Install frontend dependencies:**
   ```powershell
   cd frontend
   npm install
   cd ..
   ```

4. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   Copy-Item frontend\.env.example frontend\.env
   ```
   Open `.env` and set `GEMINI_API_KEY` (and verify `POSTGRES_PORT` matches your Docker setup).

5. **Start PostgreSQL and Qdrant:**
   ```powershell
   docker compose up -d
   docker compose ps
   ```

6. **Apply database migrations:**
   ```powershell
   .\.venv\Scripts\alembic.exe -c backend\alembic.ini upgrade head
   ```

---

## Running the Application

Start the backend and frontend in separate terminals from the project root:

**Backend (FastAPI):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
```

**Frontend (Vite):**
```powershell
cd frontend
npm run dev
```

- **Frontend App:** http://localhost:5173
- **Backend Health:** http://localhost:8000/health (`{"status":"ok"}`)
- **Swagger UI Docs:** http://localhost:8000/docs

---

## API Overview

Full request/response schemas are documented in [docs/api_reference.md](./docs/api_reference.md) and [docs/evaluations_api.md](./docs/evaluations_api.md).

### System & Legacy QA
| Method | Endpoint | Success | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | `200` | Service liveness check. |
| `POST` | `/chat` | `200` | Legacy single-turn dense retrieval QA endpoint. |

### Document Management (`/documents`)
| Method | Endpoint | Success | Description |
| :--- | :--- | :---: | :--- |
| `POST` | `/documents` | `202` | Upload a PDF (`file`, optional `doc_id`, `title`) and queue ingestion. |
| `GET` | `/documents` | `200` | List documents with pagination (`limit`, `offset`) and `status` filter. |
| `GET` | `/documents/{doc_id}` | `200` | Get full metadata, chunk count, and any persisted failure `error_message`. |
| `GET` | `/documents/{doc_id}/status` | `200` | Poll background processing status (`pending`, `processing`, `completed`, `failed`). |
| `DELETE` | `/documents/{doc_id}` | `200` | Delete document metadata, chunks, Qdrant vectors, and managed PDF file. |

### Conversations & Agent Chat (`/conversations`)
| Method | Endpoint | Success | Description |
| :--- | :--- | :---: | :--- |
| `POST` | `/conversations` | `201` | Create a new conversation thread. |
| `GET` | `/conversations` | `200` | List conversations ordered by most recently updated. |
| `GET` | `/conversations/{conversation_id}` | `200` | Fetch conversation metadata and message count. |
| `DELETE` | `/conversations/{conversation_id}` | `200` | Delete a conversation and cascade its messages and citations. |
| `GET` | `/conversations/{conversation_id}/messages` | `200` | Paginated message history with verified citations and excerpts. |
| `GET` | `/conversations/{conversation_id}/messages/{message_id}` | `200` | Retrieve a single message and its citations. |
| `POST` | `/conversations/{conversation_id}/messages` | `201` | Save user message, run the LangGraph agent + verifier, and store reply + citations. |

### Evaluation Results (`/evaluations`, Read-Only)
| Method | Endpoint | Success | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/evaluations` | `200` | Paginated list of evaluation runs with optional `status` filter. |
| `GET` | `/evaluations/{run_id}` | `200` | Full stored run metadata, config, and raw metrics JSON. |
| `GET` | `/evaluations/{run_id}/summary` | `200` | Structured Phase 6 (`methods`) or Phase 7 (`pipelines`, `paired_comparison`) summary. |
| `GET` | `/evaluations/{run_id}/questions` | `200` | Paginated per-question diagnostics filterable by `pipeline`, `method`, and `is_answerable`. |

---

## How the RAG, Agent & Citation Pipeline Works

### 1. RAG Ingestion & Retrieval
1. **Ingestion:** Uploaded PDFs are split page-by-page with PyMuPDF, cleaned conservatively, and chunked (`500` chars, `75` overlap) with deterministic `chunk_id`s. PostgreSQL stores all authoritative chunk text, while Qdrant indexes normalized 384-dim `BAAI/bge-small-en-v1.5` embeddings with `{chunk_id, doc_id, page}` metadata.
2. **Retrieval (`RetrievalDispatcher`):** Supports `bm25`, `dense`, `hybrid` (RRF over top-20 BM25 + top-20 dense candidates), and `hybrid_rerank` (Cross-Encoder rescoring with `cross-encoder/ms-marco-MiniLM-L-6-v2`). Full passage text is always hydrated from PostgreSQL.

### 2. LangGraph Agent Workflow
1. **Retrieve:** Runs `hybrid_rerank` retrieval and appends results to the session's `retrieved_chunk_pool`.
2. **Grade Evidence:** Gemini inspects retrieved chunks and returns `sufficient` or `insufficient` along with accepted chunk IDs (no hard-coded score threshold).
3. **Rewrite & Retry:** On insufficient evidence, Gemini rewrites the search query—skipping normalized duplicates—up to `max_retries=2`. If evidence stays insufficient, the agent abstains instead of guessing.
4. **Generate:** Produces an answer strictly from accepted passages while preserving the original question and recent conversation history.

### 3. Citation Verification
Before returning an assistant response, `CitationVerifier` checks every `[N]` reference against the supplied passages and `retrieved_chunk_pool`, ensuring exact `chunk_id`, `doc_id`, `document_title`, and 1-based `page` provenance. Out-of-range or mismatched citations are stripped, uncited non-abstention answers trigger abstention (`fail_on_uncited=True`), and verified citations are saved in PostgreSQL with `excerpt` text from `DocumentChunk.text`.

---

## Evaluation & Benchmark Results

All benchmarks run against an internal **9-paper, 2,008-chunk corpus** (`52` questions: `45` answerable with `71` manually audited chunk judgments, plus `7` unanswerable questions).

### Phase 6: Retrieval Baseline Comparison
Measured offline (`top_k=10`, `candidate_k=20`, zero Gemini calls) in run `phase6_baseline` ([docs/evaluation_report.md](./docs/evaluation_report.md)):

| Method | Recall@5 | Recall@10 | Hit@10 | MRR@10 | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.6426 | 0.7426 | 0.8667 | 0.6203 | 19.83 |
| `dense` | 0.6481 | 0.7704 | 0.8889 | 0.5702 | 46.56 |
| `hybrid` | 0.6852 | 0.7185 | 0.8444 | 0.6289 | 59.17 |
| `hybrid_rerank` | **0.7481** | **0.8333** | **0.9556** | **0.6331** | 590.96 |

### Phase 7: Single-Pass Baseline vs. LangGraph Agent
Evaluated across all `52/52` completed questions using `hybrid_rerank` + `gemini-2.5-flash` in run `phase7_agent_vs_baseline_retry1` ([docs/agent_evaluation_report.md](./docs/agent_evaluation_report.md)):

| Metric | No-Agent | LangGraph Agent |
| :--- | :---: | :---: |
| Recall@10 (final attempt / full pool) | 0.8333 / — | **0.8444** / **0.8667** |
| Answer Token F1 (answered only) | 0.4779 | **0.5016** |
| Citation Page Precision | 0.6752 | **0.8358** |
| Citation Qrels Chunk Precision | 0.4701 | **0.7463** |
| Unanswerable Abstention Rate (`7/7`) | 1.0000 | 1.0000 |
| Abstention F1 | **0.9333** | 0.8235 |
| Avg Latency (ms) | **3716.59** | 9313.13 |

---

## Testing

**Backend (`unittest`):**
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -p "test_*.py"
```

**Benchmark Corpus Validation:**
```powershell
.\.venv\Scripts\python.exe backend\scripts\validate_benchmark.py
```

**Frontend (Vitest, ESLint & Build):**
```powershell
cd frontend
npm run test
npm run lint
npm run build
```

---

## Known Limitations & Future Improvements

### Current Limitations
- **Guest Authentication:** Conversations currently map to a shared guest user (`guest@retrieveiq.local`) rather than per-user login/JWT auth.
- **In-Process Ingestion Tasks:** Uploads run via FastAPI `BackgroundTasks`; restarting the server mid-ingestion can leave a job stuck in `processing`.
- **CPU Inference & In-Memory BM25:** Local CPU embedding/cross-encoder inference (~590 ms per `hybrid_rerank` query) and an in-memory BM25 index target moderate corpus sizes.
- **Text Excerpts Instead of PDF Rendering:** The Citation Inspector displays chunk text and page metadata rather than rendering interactive PDF pages.
- **Provenance vs. Faithfulness:** `CitationVerifier` validates retrieval provenance (`chunk_id`, `doc_id`, `page`), not semantic entailment.

### Planned Improvements
- JWT/OAuth user authentication and per-user document isolation.
- External task queue (Celery / ARQ + Redis) for resilient background ingestion.
- Synchronized in-browser PDF page viewer with highlighted source passages.
- Incremental BM25 indexing and SSE token streaming for chat responses.

---

## Author

- **GitHub:** [https://github.com/mahiag17](https://github.com/mahiag17)
