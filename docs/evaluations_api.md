# RetrieveIQ — Phase 8 Stage 6: Evaluation Results API

This document specifies the four read-only FastAPI endpoints that expose stored Phase 6 retrieval benchmarks and Phase 7 Agent vs. No-Agent evaluations from PostgreSQL (`evaluation_runs`).

All endpoints are strictly **read-only** (`GET` only), never trigger Gemini or retrieval re-execution, and never recalculate stored metrics.

---

## 1. Endpoints Overview

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/evaluations` | Paginated list of evaluation runs (compact metadata, no per-question payloads). |
| `GET` | `/evaluations/{run_id}` | Full stored evaluation run record (`config` + complete `metrics` JSON). |
| `GET` | `/evaluations/{run_id}/summary` | Frontend-friendly summary preserving Phase 6 `methods` vs. Phase 7 `pipelines` and `paired_comparison`. |
| `GET` | `/evaluations/{run_id}/questions` | Paginated per-question results when available, or a clear availability notice when absent. |

Unknown `run_id` UUIDs return **HTTP `404`**. Malformed UUIDs or out-of-range pagination/filter parameters return **HTTP `422`**. Mutating HTTP methods (`POST`, `PUT`, `PATCH`, `DELETE`) return **HTTP `405`**.

---

## 2. Phase 6 vs. Phase 7 Compatibility

Stored `evaluation_runs.metrics` documents follow two formats:

- **Phase 6 (`run_format: "phase6"`):** Stores retrieval strategy benchmarks under `metrics.methods` (`bm25`, `dense`, `hybrid`, `hybrid_rerank`), with optional per-method question lists under `methods.<method>.per_question` and `methods.<method>.unanswerable_diagnostics.per_question`.
- **Phase 7 (`run_format: "phase7"`):** Stores Agent vs. No-Agent comparison benchmarks under `metrics.pipelines` (`no_agent`, `agent`), optional `metrics.paired_comparison`, and per-question records under `pipelines.<pipeline>.per_question` (or top-level `metrics.per_question`).

Both formats are served without changing their stored representation, without discarding extra fields, and without fabricating missing metrics.

---

## 3. Endpoint Specifications & Examples

### A. `GET /evaluations`

**Query Parameters:**
- `limit` (`int`, optional, default `20`, range `1–100`): Maximum number of runs to return.
- `offset` (`int`, optional, default `0`, `>= 0`): Number of runs to skip (ordered newest first by `created_at DESC, id DESC`).
- `status` (`str`, optional, length `1–32`): Exact run status filter (e.g., `completed`, `completed_with_errors`, `running`, `failed`, `pending`).

On PostgreSQL, this query projects only compact top-level JSONB metadata keys and object key names—large `per_question` arrays are never transferred.

**Response Schema (`EvaluationRunListResponse`):**
```json
{
  "items": [
    {
      "id": "e3fc848a-7be7-47c3-a09f-e985631a8386",
      "run_name": "phase7_agent_vs_baseline_retry1",
      "status": "completed",
      "run_format": "phase7",
      "phase": "phase7_agent_vs_baseline",
      "schema_version": "1.0.0",
      "evaluated_at": "2026-12-25T06:27:02.728981+00:00",
      "created_at": "2026-12-25T06:24:16.330647Z",
      "config": {
        "retrieval_method": "hybrid_rerank",
        "top_k": 10,
        "candidate_k": 20,
        "max_retries": 2,
        "gemini_model": "gemini-2.5-flash",
        "skip_judge": true
      },
      "methods": [],
      "pipelines": ["no_agent", "agent"],
      "counts": {
        "total_questions": 52,
        "answerable": 45,
        "unanswerable": 7,
        "relevant_chunk_ids": 71
      },
      "corpus": {
        "documents": 9,
        "chunks": 2008
      },
      "has_paired_comparison": true,
      "has_per_question": true
    }
  ],
  "total": 1,
  "limit": 20,
  "offset": 0
}
```

---

### B. `GET /evaluations/{run_id}`

Returns the complete stored `EvaluationRun` record (`id`, `run_name`, `status`, `run_format`, `created_at`, `config`, and verbatim `metrics` JSON).

---

### C. `GET /evaluations/{run_id}/summary`

Returns aggregate run metadata, `config`, `corpus`, `counts`, `warmup`, and either Phase 6 `methods` or Phase 7 `pipelines` (+ `paired_comparison` when present), with `per_question` arrays stripped.

#### Example Phase 6 Response
```json
{
  "id": "89074588-26e0-433a-81e7-2f5729ded78e",
  "run_name": "phase6_baseline",
  "status": "completed",
  "run_format": "phase6",
  "phase": null,
  "run_status": null,
  "schema_version": "1.0.0",
  "evaluated_at": "2026-12-24T08:31:57.296480+00:00",
  "created_at": "2026-12-24T08:29:08.698571Z",
  "benchmark_version": "1.0.0",
  "benchmark_sha256": "...",
  "qrels_sha256": "...",
  "qrels_reviewed": true,
  "corpus": {"documents": 9, "chunks": 2008},
  "counts": {"answerable": 45, "unanswerable": 7, "relevant_chunk_ids": 71},
  "warmup": null,
  "config": {
    "methods": ["bm25", "dense", "hybrid", "hybrid_rerank"],
    "top_k": 10,
    "candidate_k": 20
  },
  "methods": {
    "hybrid_rerank": {
      "method": "hybrid_rerank",
      "metrics": {
        "count": 45,
        "recall_at_5": 0.7481,
        "recall_at_10": 0.8333,
        "hit_at_5": 0.8222,
        "hit_at_10": 0.9556,
        "mrr_at_10": 0.6331
      },
      "latency": {
        "all_queries_ms": {"mean_ms": 590.96, "p50_ms": 579.71, "p95_ms": 904.97}
      },
      "warmup": {"first_warmup_ms": 3533.2, "classification": "cold_cross_encoder_load_only"},
      "unanswerable_diagnostics": {"question_count": 7}
    }
  },
  "pipelines": null,
  "paired_comparison": null,
  "error": null,
  "extra_metrics": {}
}
```

#### Example Phase 7 Response
```json
{
  "id": "e3fc848a-7be7-47c3-a09f-e985631a8386",
  "run_name": "phase7_agent_vs_baseline_retry1",
  "status": "completed",
  "run_format": "phase7",
  "phase": "phase7_agent_vs_baseline",
  "run_status": "completed",
  "schema_version": "1.0.0",
  "evaluated_at": "2026-12-25T06:27:02.728981+00:00",
  "created_at": "2026-12-25T06:24:16.330647Z",
  "benchmark_version": "1.0.0",
  "corpus": {"documents": 9, "chunks": 2008},
  "counts": {"total_questions": 52, "answerable": 45, "unanswerable": 7, "relevant_chunk_ids": 71},
  "config": {"retrieval_method": "hybrid_rerank", "top_k": 10, "candidate_k": 20, "max_retries": 2},
  "methods": null,
  "pipelines": {
    "no_agent": {
      "pipeline": "no_agent",
      "total_questions": 52,
      "completed_questions": 52,
      "error_count": 0,
      "errors": [],
      "retrieval_final_attempt": {"recall_at_5": 0.7481, "recall_at_10": 0.8333, "mrr_at_10": 0.6331},
      "answer_quality": {"mean_token_f1_all": 0.4673},
      "citation_quality": {"valid_citation_rate": 1.0},
      "abstention_quality": {"abstention_f1": 0.9333}
    },
    "agent": {
      "pipeline": "agent",
      "total_questions": 52,
      "completed_questions": 52,
      "error_count": 0,
      "errors": [],
      "retrieval_final_attempt": {"recall_at_5": 0.7593, "recall_at_10": 0.8444, "mrr_at_10": 0.6206},
      "retrieval_cumulative_pool": {"recall_at_10": 0.8333, "full_pool_recall": 0.8667},
      "agent_retry_diagnostics": {"answerable_first_pass_sufficiency_rate": 0.8667}
    }
  },
  "paired_comparison": {
    "has_pipeline_errors": false,
    "common_ok_question_count": 52,
    "common_answerable_count": 45
  },
  "error": null,
  "extra_metrics": {}
}
```

---

### D. `GET /evaluations/{run_id}/questions`

**Query Parameters:**
- `limit` (`int`, optional, default `20`, range `1–100`)
- `offset` (`int`, optional, default `0`, `>= 0`)
- `pipeline` (`str`, optional, length `1–64`): Filter Phase 7 question entries to a single pipeline (e.g., `no_agent` or `agent`).
- `method` (`str`, optional, length `1–64`): Filter Phase 6 per-method question entries (e.g., `bm25`, `dense`, `hybrid`, `hybrid_rerank`).
- `is_answerable` (`bool`, optional): Filter by `true` (answerable) or `false` (unanswerable).

#### Behavior When Per-Question Data Is Available
- **Phase 7 (`pipelines.<pipeline>.per_question`):** Questions are grouped by `question_id` with `pipelines: {"no_agent": {...}, "agent": {...}}` (or top-level `per_question` list preserved directly).
- **Phase 6 with per-method records (`methods.<method>.per_question`):** Questions are grouped by `question_id` with `methods: {"bm25": {...}, ...}`, without fabricating Phase 7 answer/citation fields (`pipelines: null`).

#### Behavior When Per-Question Data Is Unavailable (e.g., Phase 6 aggregate-only runs)
Instead of failing with `404`/`500` or fabricating rows, the endpoint returns **HTTP `200 OK`** with `available: false`, an empty `items` array, `total: 0`, and a clear explanation in `message`:

```json
{
  "run_id": "11111111-2222-3333-4444-555555555555",
  "run_name": "phase6_aggregate_only",
  "status": "completed",
  "run_format": "phase6",
  "available": false,
  "message": "Per-question results are not stored for this Phase 6 evaluation run.",
  "items": [],
  "total": 0,
  "limit": 20,
  "offset": 0
}
```
