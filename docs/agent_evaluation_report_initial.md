# RetrieveIQ — Phase 7: Agent vs. No-Agent Evaluation Report

> **Scope:** Evaluates RetrieveIQ's single-pass `hybrid_rerank` RAG baseline (`no_agent`) against the LangGraph agent (`agent`) on RetrieveIQ's **9-paper, 2,008-chunk benchmark** (`45` answerable questions / `71` audited qrels + `7` unanswerable questions).

## 1. Configuration & Provenance

- **Run Name / ID:** `phase7_agent_vs_baseline` / `d3a8bde4-5846-4455-9df4-0335d0e6dc37`
- **Timestamp (UTC):** `2026-12-25T06:14:29.208015+00:00`
- **Benchmark / Qrels SHA-256:** `b5483f3ff0ce...` / `ea974bb5a28d...` (`reviewed=True`)
- **Retrieval Method:** `hybrid_rerank` (`top_k=10`, `candidate_k=20`, `doc_id=None`)
- **LLM / Agent Settings:** model=`gemini-2.5-flash`, `max_retries=2`, `score_threshold=None`, `skip_judge=True`
- **Warm-Up Isolated:** `15644.5 ms` prior to steady-state timing

## 2. Side-by-Side Comparison

| Metric | No-Agent (`no_agent`) | Agent (`agent` Final Attempt) | Agent (`agent` Cumulative Pool) |
| :--- | :---: | :---: | :---: |
| Recall@5 | 0.7358 | 0.7928 | 0.7928 |
| Recall@10 | 0.8293 | 0.8604 | 0.8468 |
| Hit@5 | 0.8049 | 0.8649 | 0.8649 |
| Hit@10 | 0.9512 | 0.9459 | 0.9459 |
| MRR@10 | 0.6257 | 0.6538 | 0.6735 |
| Full-Pool Recall (all attempts) | — | — | 0.8874 |
| Answer Token F1 (all answerable) | 0.4611 | 0.4810 | — |
| Answer Bigram F1 (all answerable) | 0.2587 | 0.2800 | — |
| Answer Key-Fact Recall (all answerable) | 0.7065 | 0.6974 | — |
| Answer Numeric Recall | 0.7719 | 0.7954 | — |
| Answer Token F1 (answered only) | 0.4726 | 0.5085 | — |
| Valid Citation Rate | 1.0000 | 1.0000 | — |
| Invalid/Out-of-Range Citation Rate | 0.0000 | 0.0000 | — |
| Provenance Failure Rate | 0.0000 | 0.0000 | — |
| Uncited Answer Rate | 0.0000 | 0.0000 | — |
| Citation Page Precision | 0.6607 | 0.8545 | — |
| Citation Qrels Chunk Precision | 0.4554 | 0.7455 | — |
| Unanswerable Correct Abstentions | 7 | 4 | — |
| Unanswerable Abstention Rate | 1.0000 | 1.0000 | — |
| Answerable False Abstentions | 1 | 2 | — |
| False Abstention Rate | 0.0244 | 0.0541 | — |
| Abstention Precision | 0.8750 | 0.6667 | — |
| Abstention Recall | 1.0000 | 1.0000 | — |
| Abstention F1 | 0.9333 | 0.8000 | — |
| Abstention Overall Accuracy | 0.9792 | 0.9512 | — |
| Avg Total Latency (ms) | 3643.65 | 8584.86 | — |
| P50 Latency (ms) | 3096.51 | 6329.39 | — |
| P95 Latency (ms) | 6372.51 | 18187.14 | — |
| Gemini Calls / Query | 1.19 | 2.83 | — |
| Total Gemini Calls | 62 | 147 | — |
| Pipeline Errors (excluded from OK) | 4 | 11 | — |

## 3. Agent Retry & Stage Latency Breakdown

- **First-Pass Sufficiency Rate (answerable):** 0.8649
- **Retry-Triggered Rate (answerable):** 0.1351
- **Retry Recovery Rate (among retried answerable):** 0.6000
- **Avg Retrieval Attempts / Question (all / answerable):** 1.39 / 1.22
- **Agent Gemini Calls Breakdown:** generate=45, grade=79, rewrite=23, judge=0

## 4. Limitations & Interpretation Notes

- **Deterministic answer overlap:** Token/Bigram F1 and key-fact recall measure lexical agreement with `expected_answer` after stripping `[N]` citation tags; valid paraphrases can score lower than verbatim excerpts.
- **Provenance vs. faithfulness:** `valid_citation_rate` verifies that cited chunks actually came from retrieved/accepted context with intact `chunk_id`, `doc_id`, and `page` metadata; provenance validity does not prove semantic entailment.
- **Benchmark scale:** Results reflect RetrieveIQ's 9-paper, 2,008-chunk corpus and single-page audited qrels.
