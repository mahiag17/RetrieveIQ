# RetrieveIQ — Phase 4: First End-to-End Answer (`POST /chat`)

Phase 4 connects dense retrieval over Qdrant + PostgreSQL with grounded Gemini answer generation and strict page-level citation validation.

## 1. Architecture & Request Flow

```text
POST /chat {"question": "...", "top_k": 5}
  │
  ▼
DenseRetriever.retrieve()
  ├── EmbeddingGenerator.embed_query()  ──► 384-dim BGE query vector (with instruction prefix)
  ├── QdrantVectorStore.search()        ──► top-k chunk_ids + scores (cosine)
  └── PostgreSQL DocumentChunk + Document JOIN ──► exact text, title, doc_id, 1-based page
  │
  ▼
build_qa_user_prompt() + GROUNDED_QA_SYSTEM_PROMPT
  │   (numbered passages: [1] Document: ... | Page: ...)
  ▼
GeminiLLM.generate_answer()             ──► Google Gen AI SDK (gemini-2.5-flash)
  │
  ▼
validate_and_map_citations()            ──► strips fabricated [N], maps valid [N] -> CitationResponse
  │
  ▼
HTTP 200 ChatResponse
```

## 2. Environment Configuration

Add your Gemini API key to `.env` (never commit `.env`):

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL_NAME=gemini-2.5-flash
GEMINI_TIMEOUT_SECONDS=30.0
RETRIEVAL_TOP_K=5
RETRIEVAL_MAX_TOP_K=20
```

Ensure PostgreSQL (port configured in `.env`) and Qdrant (`6333`) are running and ingested (`backend/scripts/ingest_papers.py`).

## 3. Starting the Backend

From the repository root (`RetrieveIQ/`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
```

Verify liveness:

```powershell
curl.exe http://127.0.0.1:8000/health
```

## 4. Testing `/chat` via Swagger UI

1. Open `http://localhost:8000/docs` in your browser.
2. Expand **`POST /chat`** and click **Try it out**.
3. Submit a request body:
   ```json
   {
     "question": "What is the main idea behind the Transformer architecture?",
     "top_k": 5
   }
   ```
4. Inspect the grounded answer, `citations` array (`citation_number`, `doc_id`, `document_title`, `page`, `chunk_id`), and `retrieved_passages`.

## 5. Testing `/chat` from PowerShell

```powershell
$body = @{
    question = "What is the main idea behind the Transformer architecture?"
    top_k    = 5
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/chat" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body | ConvertTo-Json -Depth 5
```

Example response structure:

```json
{
  "question": "What is the main idea behind the Transformer architecture?",
  "answer": "The Transformer is a sequence transduction architecture based solely on attention mechanisms, dispensing with recurrence and convolutions entirely [1].",
  "citations": [
    {
      "citation_number": 1,
      "doc_id": "attention_is_all_you_need",
      "document_title": "Attention Is All You Need",
      "page": 1,
      "chunk_id": "attention_is_all_you_need_p0001_c0000_..."
    }
  ],
  "retrieved_passages": 5
}
```

## 6. Citation Mapping & Grounding Limitations (Phase 4)

- **Validated citations only:** `validate_and_map_citations()` verifies every `[N]` marker against `1..len(passages)`. Any out-of-range marker is stripped and never returned in `citations`.
- **PostgreSQL provenance:** `doc_id`, `document_title`, `page`, and `text` always come from PostgreSQL `documents` and `document_chunks` rows rather than Qdrant payloads or LLM memory.
- **Current Phase 4 scope limitations:**
  - Uses **dense retrieval only** (no BM25 keyword search or Reciprocal Rank Fusion yet). Exact symbol/equation queries may have lower recall than hybrid retrieval.
  - No cross-encoder reranking or LangGraph evidence-grading loop yet.
  - Single-turn stateless `/chat` (conversation persistence and multi-paper comparison are reserved for later phases).
