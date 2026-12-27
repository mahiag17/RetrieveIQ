# RetrieveIQ — Phase 8 API Reference

Complete reference for the RetrieveIQ FastAPI HTTP API (`create_app()` in `backend/app/main.py`).

Interactive Swagger/OpenAPI documentation is served automatically at `/docs` and `/openapi.json`.

---

## 1. Error Format & Standard Status Codes

All application and HTTP errors return FastAPI's JSON payload matching `ErrorResponse`:

```json
{
  "detail": "Human-readable error explanation."
}
```

| Status | Meaning |
| :--- | :--- |
| `400` | Invalid upload (non-PDF extension/MIME, missing `%PDF-` header, corrupt, empty, or encrypted PDF). |
| `404` | Unknown `doc_id`, `conversation_id`, `message_id`, or `run_id` (or conversation owned by another user). |
| `405` | Unsupported mutation HTTP method (for example, `POST`/`DELETE` on read-only `/evaluations*`). |
| `409` | Duplicate `doc_id` on upload, or attempting to delete a `processing` document. |
| `413` | Uploaded PDF exceeds `MAX_UPLOAD_SIZE_BYTES`. |
| `422` | Schema/UUID validation failure, invalid pagination bounds, or unsupported message role. |
| `502` | Upstream Gemini failure or strict citation provenance rejection during generation. |
| `503` | PostgreSQL, Qdrant, or LLM configuration/rate-limit unavailability. |

---

## 2. Health & Single-Turn Chat

### `GET /health`
Returns service liveness (`200 OK`): `{"status": "ok"}`.

### `POST /chat`
Single-turn dense-retrieval QA endpoint preserved for backward compatibility (see [docs/first_end_to_end_answer.md](./first_end_to_end_answer.md)).
- **Request:** `{"question": "...", "top_k": 5, "doc_id": null}`
- **Response (`200 OK`):** `ChatResponse` (`question`, `answer`, verified `citations[]`, `retrieved_passages`).

---

## 3. Document Management (`/documents`)

| Method | Path | Success | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/documents` | `202 Accepted` | Multipart upload (`file`, optional `doc_id`, `title`). Validates PDF bytes, writes `pending` record with actual `page_count`, and queues background ingestion using an independent DB session. |
| `GET` | `/documents` | `200 OK` | Paginated list (`limit` `1–100`, `offset >= 0`, optional `status` in `pending`, `processing`, `completed`, `failed`) with `chunk_count`. |
| `GET` | `/documents/{doc_id}` | `200 OK` | Full document metadata including `file_path`, `chunk_count`, and persisted `error_message` on failure. |
| `GET` | `/documents/{doc_id}/status` | `200 OK` | Lightweight status polling payload (`doc_id`, `status`, `page_count`, `chunk_count`, `error_message`, `created_at`). |
| `DELETE` | `/documents/{doc_id}` | `200 OK` | Deletes Qdrant vectors, PostgreSQL `Document` + cascaded `DocumentChunk` rows, and managed upload file (external benchmark PDFs are never deleted). |

Lifecycle transitions: `pending -> processing -> completed` or `pending -> processing -> failed` (partial DB chunks and Qdrant vectors are cleaned up and `error_message` is persisted on failure).

---

## 4. Conversations & Messages (`/conversations`)

Uses persistent guest-user scoping (`guest@retrieveiq.local` until full auth is introduced) while respecting per-user ownership boundaries (`Conversation.user_id`).

| Method | Path | Success | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/conversations` | `201 Created` | Create a conversation (optional `title`, defaults to `"New Conversation"`). |
| `GET` | `/conversations` | `200 OK` | Paginated conversations (`limit` `1–100`, `offset >= 0`) ordered by `updated_at DESC`. |
| `GET` | `/conversations/{conversation_id}` | `200 OK` | Retrieve single conversation metadata and `message_count`. |
| `DELETE` | `/conversations/{conversation_id}` | `200 OK` | Delete conversation and cascade its `messages` and `citations`. |
| `GET` | `/conversations/{conversation_id}/messages` | `200 OK` | Chronological paginated message history (`limit` `1–200`, `offset >= 0`) with ordered persisted citations (including `excerpt` from `DocumentChunk.text`, or `null` for legacy citations without a chunk). |
| `GET` | `/conversations/{conversation_id}/messages/{message_id}` | `200 OK` | Fetch a single message verifying both conversation and user ownership, including citation `excerpt` provenance. |
| `POST` | `/conversations/{conversation_id}/messages` | `201 Created` | Accepts `role: "user"` + non-empty `content` (plus optional `top_k`, `candidate_k`, `doc_id`, `max_retries`). Commits the user message, runs the Phase 7 LangGraph agent with bounded history, verifies citations via `CitationVerifier`, and atomically persists the assistant reply and numbered citations (`Citation.citation_number`) with supporting `excerpt` text. |

---

## 5. Evaluation Results (`/evaluations`)

All four endpoints are strictly read-only (`GET` only; mutations return `405 Method Not Allowed`) and support both Phase 6 (`methods`) and Phase 7 (`pipelines`, `paired_comparison`, `per_question`) formats. See [docs/evaluations_api.md](./evaluations_api.md) for detailed schemas and examples.

| Method | Path | Success | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/evaluations` | `200 OK` | Paginated list of evaluation runs (`limit` `1–100`, `offset >= 0`, optional `status`), projecting compact metadata without transferring `per_question` arrays. |
| `GET` | `/evaluations/{run_id}` | `200 OK` | Full stored `EvaluationRun` details including `config` and verbatim `metrics`. |
| `GET` | `/evaluations/{run_id}/summary` | `200 OK` | Frontend-friendly aggregate summary separating Phase 6 `methods` and Phase 7 `pipelines` + `paired_comparison`, stripping `per_question` arrays. |
| `GET` | `/evaluations/{run_id}/questions` | `200 OK` | Paginated per-question results (`limit`, `offset`, `pipeline`, `method`, `is_answerable`), or `available: false` with empty `items` and an explanatory `message` when absent. |
