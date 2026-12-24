# RetrieveIQ — Phase 6: Retrieval Evaluation Methodology & Usage

This document explains how RetrieveIQ evaluates its four retrieval strategies using the curated research-paper benchmark corpus without calling Gemini or any external generation API.

---

## 1. Benchmark & Relevance Judgments

- **Benchmark corpus (`backend/data/benchmark.json`):**
  - 9 arXiv papers (`attention_is_all_you_need`, `bert`, `gpt3`, `rag`, `sentence_bert`, `dpr`, `colbert`, `lora`, `resnet`), chunked into **2,008 chunks** in PostgreSQL (`DEFAULT_CHUNK_SIZE=500`, `DEFAULT_CHUNK_OVERLAP=75`).
  - **45 answerable questions** (`q_001`–`q_045`: 16 factual, 16 technical, 13 conceptual).
  - **7 unanswerable questions** (`q_046`–`q_052`) out of scope of the 9 papers.
- **Chunk-level relevance judgments (`backend/data/benchmark_qrels.json`):**
  - Generated via `backend/app/evaluation/qrels.py` using bidirectional `[a-z0-9]+` token-bigram overlap on each question's `(doc_id, page_number)` with overlap-tail pruning, then **manually audited** and verified against PostgreSQL (`reviewed: true`, `validation_status: manually_audited_and_db_verified`, **71 total relevant chunk IDs** across the 45 answerable questions).
  - Every `chunk_id` is verified to exist in PostgreSQL `document_chunks` with matching `(doc_id, page)` before evaluation starts.

---

## 2. Evaluated Retrieval Strategies

All four strategies run through the unified `RetrievalDispatcher` (`backend/app/retrieval/dispatcher.py`) under identical inputs:

| Method | Pipeline | Candidate Pool |
| :--- | :--- | :--- |
| `bm25` | `BM25Retriever` over PostgreSQL chunks | Final `top_k=10` |
| `dense` | `DenseRetriever` (`BAAI/bge-small-en-v1.5` + Qdrant cosine) | Final `top_k=10` |
| `hybrid` | `BM25Retriever` + `DenseRetriever` merged via RRF (`k=60`) | `candidate_k=20`, final `top_k=10` |
| `hybrid_rerank` | `HybridRetriever` -> `CrossEncoderReranker` (`ms-marco-MiniLM-L-6-v2`) | `candidate_k=20`, final `top_k=10` |

### Fairness Controls
- **Full-corpus search:** `doc_id=None` on every query (never hints gold `doc_id`).
- **Identical cutoff & candidate pool:** `top_k=10` (with optional `--include-recall-20`) and `candidate_k=20`.
- **No Gemini calls:** Pure retrieval metrics only; zero LLM calls.
- **Warm-up vs. steady-state timing:** Warm-up queries run before timed repetitions (`repetitions=3` by default) so lazy model weights and DB/Qdrant connections settle outside steady-state timings. Warm-up diagnostics explicitly distinguish cold model loads from reused already-loaded models (`included_cold_start` & `classification`).

---

## 3. Metrics & Unanswerable Separation

Computed purely in Python via `backend/app/evaluation/metrics.py`:

- **Recall@5 & Recall@10:** Mean fraction of a question's audited relevant chunks retrieved in top 5 / top 10 (`|R_q ∩ C_{q,K}| / |R_q|`).
- **Hit@5 & Hit@10:** Mean binary indicator that at least one audited relevant chunk appears in top 5 / top 10.
- **MRR@10:** Mean of `1 / rank` of the first relevant chunk within top 10 (`0` on miss).
- **Latency:** Average (`mean_ms`), median (`p50_ms`), and `p95_ms` across steady-state query repetitions.
- **Unanswerable separation:** The 7 unanswerable questions are **never** included in Recall@K or MRR@10. Instead, `unanswerable_diagnostics` records their separate retrieved chunk metadata, latency, and `top1_score` distributions (`min`, `mean`, `p50`, `p95`, `max`) alongside answerable `top1_score` stats to guide future abstention thresholds.

---

## 4. Database Persistence & CLI Usage

Completed runs persist configuration, SHA-256 checksums, corpus counts, aggregate metrics, latency summaries, unanswerable diagnostics, and lightweight per-question diagnostics (without retrieved passage text) to PostgreSQL `evaluation_runs`. Failed runs record `status="failed"` with error details.

### Run the Offline Evaluation Tests
```powershell
.\.venv\Scripts\python.exe -m unittest backend\tests\test_evaluation_metrics.py backend\tests\test_evaluation_qrels.py backend\tests\test_evaluation_runner.py -v
```

### Run Live Evaluation Across All Four Methods
```powershell
.\.venv\Scripts\python.exe backend\scripts\run_eval.py --run-name phase6_baseline
```

### Useful CLI Options
```powershell
# Evaluate specific methods with 3 repetitions and top_k=10
.\.venv\Scripts\python.exe backend\scripts\run_eval.py --methods bm25 dense hybrid hybrid_rerank --top-k 10 --candidate-k 20 --repetitions 3

# Dry run (no PostgreSQL evaluation_runs row and no Markdown overwrite)
.\.venv\Scripts\python.exe backend\scripts\run_eval.py --dry-run

# Include Stage-1 K=20 comparison (raises top_k to 20)
.\.venv\Scripts\python.exe backend\scripts\run_eval.py --include-recall-20 --output docs\evaluation_report.md
```

---

## 5. Limitations

- **Corpus scope:** Results reflect RetrieveIQ's 9-paper, 2,008-chunk research benchmark rather than a general-purpose retrieval benchmark.
- **Single-page qrels ceiling:** Relevance judgments cover the single cited page in `benchmark.json` per question; valid mentions on uncited pages are not marked relevant.
- **CPU execution:** BM25 runs in memory on CPU alongside local CPU inference for `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Sequential warm-up sharing:** Because `hybrid` and `hybrid_rerank` share components already loaded by `bm25`/`dense` inside one `RetrievalDispatcher`, only the first caller initializing a model incurs cold-start load cost.
