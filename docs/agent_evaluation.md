# RetrieveIQ — Phase 7: Agent vs. No-Agent Evaluation Methodology

This document describes the Phase 7 evaluation harness comparing RetrieveIQ's single-pass RAG baseline (`no_agent`) against the LangGraph evidence-grading and query-rewriting agent (`agent`).

## 1. Compared Pipelines

Both pipelines run under identical corpus, retrieval, prompt, model, and verification conditions:

- **Benchmark & Qrels:** All `52` questions from `backend/data/benchmark.json` (`45` answerable + `7` unanswerable) and the audited `71`-chunk relevance dataset in `backend/data/benchmark_qrels.json` (`reviewed=true`, `validation_status=manually_audited_and_db_verified`).
- **Retrieval:** `RetrievalDispatcher` using `hybrid_rerank`, `top_k=10`, `candidate_k=20`, and `doc_id=None` (full corpus search across all 9 ingested research papers / 2,008 chunks).
- **LLM & Prompting:** Both pipelines use the same configured Gemini model (`GeminiLLM`), the same `GROUNDED_QA_SYSTEM_PROMPT`, and numbered passage formatting.
- **Citation Verification:** Both pipelines pass generated answers through the same Stage 3 `CitationVerifier`.

### Pipeline A (`no_agent`)
1. Retrieve once via `hybrid_rerank` (`top_k=10`, `candidate_k=20`).
2. If passages are empty, abstain without calling Gemini; otherwise call `GeminiLLM.generate_answer(...)`.
3. Verify citations with `CitationVerifier` against that query's retrieved passage pool.

### Pipeline B (`agent`)
1. Run the compiled LangGraph workflow (`create_agent_workflow`):
   - Retrieve via `hybrid_rerank` (`top_k=10`, `candidate_k=20`).
   - Grade evidence sufficiency semantically with `GeminiEvidenceGrader` (`score_threshold=None`, no hard-coded reranker score cutoff).
   - If insufficient, rewrite the search query via `GeminiQueryRewriter` and retry retrieval up to `max_retries=2` times (at most 3 retrieval attempts total, halting early on duplicate normalized queries).
   - Generate grounded answer via `GeminiLLM.generate_answer(...)` using **only** `accepted_passages`, or abstain cleanly without generation if evidence remains insufficient.
2. Verify citations with `CitationVerifier` against `retrieved_chunk_pool` (and accepted passage numbering).

## 2. Evaluation Metrics

### A. Retrieval Quality (`45` Answerable Questions)
Computed using the Phase 6 metric functions in `backend/app/evaluation/metrics.py` (`Recall@5`, `Recall@10`, `Hit@5`, `Hit@10`, `MRR@10`).

- For `agent`, **final-attempt retrieval metrics** (`current_passages` from the final attempt) are strictly separated from **cumulative retrieval-pool metrics** (`retrieved_chunk_pool`, plus `full_pool_recall`).
- Additional agent diagnostics: `answerable_first_pass_sufficiency_rate`, `answerable_retry_triggered_rate`, `answerable_retry_recovery_rate`, and `avg_retrieval_attempts_all`.

### B. Answer Quality (`45` Answerable Questions)
Deterministic metrics compare each answer against `expected_answer` after stripping inline citation tags (`[N]`):
- **Token-level F1 (`token_f1`)**: Multiset token F1 over lowercased alphanumeric tokens (`abstained` answers score `0.0`).
- **Bigram F1 (`bigram_f1`)**: Multiset bigram F1 measuring phrase overlap.
- **Key-Fact & Numeric Recall (`key_fact_recall`, `numeric_recall`)**: Fraction of reference numbers/measurements and non-stopword content terms present in the answer.
- **Optional LLM-as-Judge**: Disabled when `--skip-judge` is passed; when enabled, reports `0–2` score separately without altering deterministic metrics.

*Limitation:* Lexical F1 and key-fact overlap reward exact wording/numbers rather than full semantic equivalence; paraphrased correct answers can score lower than exact phrasing, while false abstentions score `0.0`.

### C. Citation Quality
Reported across generated attempts and non-abstaining answers:
- `valid_citation_rate`: Fraction of non-abstaining answers passing `CitationVerifier` with at least one valid citation.
- `invalid_or_out_of_range_citation_rate`: Fraction of generated answers from which invalid/out-of-range markers were removed.
- `citation_provenance_failure_rate`: Fraction of generated answers failing metadata provenance checks (`chunk_id`, `doc_id`, `document_title`, `page`).
- `uncited_answer_rate`: Fraction of non-abstention generations flagged for zero citations.
- `citation_page_precision` & `citation_qrels_chunk_precision`: Among answerable citations, fraction matching `benchmark.json`'s expected `(doc_id, page)` and `benchmark_qrels.json`'s relevant `chunk_id`s.

*Important Distinction:* `CitationVerifier` guarantees **citation provenance validity** (every citation corresponds to an actually retrieved/accepted chunk with exact `doc_id`, `document_title`, and 1-based `page`). Provenance validity does **not** prove **semantic claim faithfulness**.

### D. Abstention Quality & Benchmark Coverage (`45` Answerable + `7` Unanswerable)
Reported with explicit denominators in two separated groups so API errors are never disguised as abstentions or answers:
- **Successful-Evaluation Classification Metrics (`successful_evaluation_metrics`, over `status == "ok"` queries only):**
  - `unanswerable_abstention_rate_ok` / `recall` (`TP / evaluated_ok_unanswerable`)
  - `false_abstention_rate_ok` (`FP / evaluated_ok_answerable`)
  - `precision`, `recall`, `f1`, and `accuracy` (`(TP + TN) / evaluated_ok_count`)
- **Benchmark-Level Coverage (`benchmark_coverage`, over all `52` benchmark questions):**
  - `unanswerable_abstention_coverage` (`TP / 7`, labeled separately from OK-only recall)
  - `unanswerable_error_rate` (`unanswerable_errors / 7`)
  - `answerable_answered_coverage` (`TN / 45`), `answerable_false_abstention_coverage` (`FP / 45`), and `answerable_error_rate` (`answerable_errors / 45`)

Gemini API/rate-limit/service errors are recorded under `error_count`/`errors` and excluded from `successful_evaluation_metrics` while reducing `benchmark_coverage`.

### E. Paired Common-Subset Comparison (`paired_comparison`)
Whenever pipeline errors occur, per-pipeline `status == "ok"` subsets differ. Alongside all-OK metrics (explicitly annotated with their per-pipeline denominators), the evaluator computes `paired_comparison` strictly over the intersection of questions that succeeded in **both** pipelines (`common_ok_question_count`, `common_answerable_count`), reporting paired `Recall@5`, `Recall@10`, `MRR@10` (or `MRR@K`), `mean_token_f1_all`, and `excluded_question_ids` per pipeline.

### F. Latency, Gemini Call Cost, Transient Retry Policy & Run Status
- Warm-up `hybrid_rerank` execution runs before steady-state query timing and is recorded separately.
- `latency.total_ms` (`mean_ms`, `p50_ms`, `p95_ms`) and `latency.per_stage_ms` (`retrieve`, `grade`, `rewrite`, `generate`, `verify_citations`) are recorded separately.
- `gemini_cost` tracks `total_calls`, `avg_calls_per_query`, and per-stage call counts (`generate`, `grade`, `rewrite`, `judge`).
- **Transient Retry Policy (`_GeminiCallManager`):** Applies uniformly to `generate`, `grade`, `rewrite`, and `judge` with no nested retries. Retries up to **4 times after the initial call** (`2.0s` base exponential backoff with `[0%, 25%]` bounded jitter, capped at `60.0s`, honoring HTTP `Retry-After` headers) strictly on transient HTTP `429`/`503`/`408`/`502`/`504`, `RESOURCE_EXHAUSTED`, rate-limit/quota, service unavailable, and `TimeoutError` failures; permanent auth (`401`/`403`/missing key), bad-request (`400`), or malformed-JSON errors are never retried.
- **Database Status (`evaluation_runs.status`):** Uses `completed` only when both pipelines finish with `0` errors; `completed_with_errors` when at least one question fails cleanly into `errors`; and `failed` only for unrecoverable run-level failures.

## 3. Running the Evaluation CLI

Script: `backend/scripts/run_agent_eval.py`

```powershell
# Small 3-question smoke test (no LLM judge, paced to respect Gemini rate limits)
.\.venv\Scripts\python.exe backend\scripts\run_agent_eval.py `
  --run-name phase7_smoke_eval `
  --question-ids q_001 q_026 q_046 `
  --skip-judge `
  --delay-seconds 0.5

# Full 52-question run with resumable checkpoint cache (deterministic metrics only)
.\.venv\Scripts\python.exe backend\scripts\run_agent_eval.py `
  --run-name phase7_agent_vs_baseline `
  --skip-judge `
  --delay-seconds 0.5 `
  --cache-file backend\data\phase7_eval_cache.json
```

Useful flags:
- `--limit N` / `--question-ids ...`: Run a subset for smoke testing.
- `--skip-judge`: Skip optional Gemini judge calls (recommended for predictable cost/rate limits).
- `--delay-seconds FLOAT`: Delay between Gemini calls (with automatic 429 exponential backoff).
- `--cache-file PATH`: Checkpoint completed per-question records for safe resume.
- `--dry-run` / `--no-db`: Skip writing to PostgreSQL `evaluation_runs`.
- `--output PATH`: Output Markdown report path (default: `docs/agent_evaluation_report.md`).

## 4. Offline Tests

```powershell
.\.venv\Scripts\python.exe -m unittest backend\tests\test_agent_evaluation.py -v
```
