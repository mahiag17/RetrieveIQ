# RetrieveIQ — Phase 7: Agent vs. No-Agent Evaluation Report

> **Scope:** Evaluates RetrieveIQ's single-pass `hybrid_rerank` RAG baseline (`no_agent`) against the LangGraph agent (`agent`) on RetrieveIQ's **9-paper, 2,008-chunk benchmark** (`45` answerable questions / `71` audited qrels + `7` unanswerable questions).

## 1. Configuration & Provenance

- **Run Name / ID / Status:** `phase7_agent_vs_baseline_retry1` / `e3fc848a-7be7-47c3-a09f-e985631a8386` / `completed`
- **Timestamp (UTC):** `2026-12-25T06:27:02.728981+00:00`
- **Benchmark / Qrels SHA-256:** `b5483f3ff0ce...` / `ea974bb5a28d...` (`reviewed=True`)
- **Retrieval Method:** `hybrid_rerank` (`top_k=10`, `candidate_k=20`, `doc_id=None`)
- **LLM / Agent Settings:** model=`gemini-2.5-flash`, `max_retries=2`, `score_threshold=None`, `skip_judge=True`
- **Warm-Up Isolated:** `15423.2 ms` prior to steady-state timing

## 2. All-Successful-Questions Side-by-Side Comparison

> Note: Per-pipeline OK subsets — `no_agent`: `n=52/52` (answerable OK `n=45`, unanswerable OK `n=7`); `agent`: `n=52/52` (answerable OK `n=45`, unanswerable OK `n=7`).

| Metric (Denominator) | No-Agent (`no_agent`) | Agent (`agent` Final Attempt) | Agent (`agent` Cumulative Pool) |
| :--- | :---: | :---: | :---: |
| Recall@5 (OK answerable) | 0.7481 | 0.7593 | 0.7481 |
| Recall@10 (OK answerable) | 0.8333 | 0.8444 | 0.8333 |
| Hit@5 (OK answerable) | 0.8222 | 0.8444 | 0.8222 |
| Hit@10 (OK answerable) | 0.9556 | 0.9556 | 0.9556 |
| MRR@10 (OK answerable) | 0.6331 | 0.6206 | 0.6331 |
| Full-Pool Recall (OK answerable, all attempts) | — | — | 0.8667 |
| Answer Token F1 (OK answerable) | 0.4673 | 0.4682 | — |
| Answer Bigram F1 (OK answerable) | 0.2598 | 0.2613 | — |
| Answer Key-Fact Recall (OK answerable) | 0.7088 | 0.6793 | — |
| Answer Numeric Recall (OK numeric) | 0.7933 | 0.7972 | — |
| Answer Token F1 (answered OK only) | 0.4779 | 0.5016 | — |
| Valid Citation Rate (non-abstaining OK) | 1.0000 | 1.0000 | — |
| Invalid/Out-of-Range Citation Rate (gen OK) | 0.0000 | 0.0000 | — |
| Provenance Failure Rate (gen OK) | 0.0000 | 0.0000 | — |
| Uncited Answer Rate (gen OK) | 0.0000 | 0.0000 | — |
| Citation Page Precision (emitted ans citations) | 0.6752 | 0.8358 | — |
| Citation Qrels Chunk Precision (emitted ans citations) | 0.4701 | 0.7463 | — |
| Unanswerable OK Evaluated / Total | 7 | 7 | — |
| Unanswerable Correct Abstentions | 7 | 7 | — |
| Unanswerable Errors (excluded from OK) | 0 | 0 | — |
| Unanswerable Abstention Rate (OK recall) | 1.0000 | 1.0000 | — |
| Unanswerable Benchmark Coverage (TP / all unans) | 1.0000 | 1.0000 | — |
| Answerable OK Evaluated / Total | 45 | 45 | — |
| Answerable Errors (excluded from OK) | 0 | 0 | — |
| Answerable False Abstentions | 1 | 3 | — |
| False Abstention Rate (OK answerable) | 0.0222 | 0.0667 | — |
| Abstention Precision (OK) | 0.8750 | 0.7000 | — |
| Abstention Recall (OK) | 1.0000 | 1.0000 | — |
| Abstention F1 (OK) | 0.9333 | 0.8235 | — |
| Abstention Overall Accuracy (OK) | 0.9808 | 0.9423 | — |
| Avg Total Latency (ms, OK queries) | 3716.59 | 9313.13 | — |
| P50 Latency (ms, OK queries) | 3294.47 | 7930.73 | — |
| P95 Latency (ms, OK queries) | 6366.77 | 18774.19 | — |
| Gemini Calls / Query (all attempted) | 1.08 | 2.85 | — |
| Total Gemini Calls | 56 | 148 | — |
| Pipeline Errors (excluded from OK) | 0 | 0 | — |

## 3. Paired Common-Subset Comparison (Intersection of OK Queries)

- **Common OK Questions:** `52` (answerable=`45`, unanswerable=`7`)
- **Excluded from Paired Set (`no_agent`):** `[]`
- **Excluded from Paired Set (`agent`):** `[]`

| Paired Metric | No-Agent | Agent (Final Attempt) | Agent (Cumulative Pool) |
| :--- | :---: | :---: | :---: |
| Paired Recall@5 (`n=45`) | 0.7481 | 0.7593 | 0.7481 |
| Paired Recall@10 (`n=45`) | 0.8333 | 0.8444 | 0.8333 |
| Paired MRR@10 (`n=45`) | 0.6331 | 0.6206 | 0.6331 |
| Paired Answer Token F1 (`n=45`) | 0.4673 | 0.4682 | — |

## 4. Agent Retry & Stage Latency Breakdown

- **First-Pass Sufficiency Rate (OK answerable):** 0.8667
- **Retry-Triggered Rate (OK answerable):** 0.1333
- **Retry Recovery Rate (among retried OK answerable):** 0.5000
- **Avg Retrieval Attempts / Question (OK all / OK answerable):** 1.46 / 1.22
- **Agent Gemini Calls Breakdown:** generate=42, grade=81, rewrite=25, judge=0

## 5. Limitations & Interpretation Notes

- **Deterministic answer overlap:** Token/Bigram F1 and key-fact recall measure lexical agreement with `expected_answer` after stripping `[N]` citation tags; valid paraphrases can score lower than verbatim excerpts.
- **Provenance vs. faithfulness:** `valid_citation_rate` verifies that cited chunks actually came from retrieved/accepted context with intact `chunk_id`, `doc_id`, and `page` metadata; provenance validity does not prove semantic entailment.
- **OK-only recall vs. benchmark coverage:** Abstention classification recall excludes errored queries from its denominator, whereas benchmark coverage divides by all benchmark unanswerable/answerable questions so errors are never disguised as 100% abstention coverage.
- **Benchmark scale:** Results reflect RetrieveIQ's 9-paper, 2,008-chunk corpus and single-page audited qrels.
