# RetrieveIQ — Phase 6 Retrieval Evaluation Report

> **Scope Note:** These results evaluate retrieval on RetrieveIQ's internal **9-paper, 2,008-chunk benchmark** (`45` answerable questions across `71` audited chunk judgments and `7` unanswerable questions). They measure RetrieveIQ's corpus performance and are **not** a general-purpose open-domain retrieval benchmark.

## 1. Run Metadata & Configuration

- **Run Name:** `phase6_baseline`
- **Evaluation Run ID:** `89074588-26e0-433a-81e7-2f5729ded78e`
- **Timestamp (UTC):** `2026-12-24T08:31:57.296480+00:00`
- **Benchmark Version / SHA-256:** `1.0.0` / `b5483f3ff0ce...`
- **Qrels SHA-256 / Status:** `ea974bb5a28d...` (`reviewed=True`)
- **Corpus State:** `9` documents, `2008` chunks
- **Retrieval Settings:** `top_k=10`, `candidate_k=20`, `doc_id=None` (full-corpus search), `repetitions=3`, `warmup_runs=1`, Gemini calls=`0`

## 2. Retrieval Accuracy & Steady-State Latency Comparison

| Method | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR@10 | Avg (ms) | P50 (ms) | P95 (ms) | Warm-Up (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.6426 | 0.7426 | 0.7556 | 0.8667 | 0.6203 | 19.83 | 18.63 | 28.54 | 156.8 (cold_bm25_index_build) |
| `dense` | 0.6481 | 0.7704 | 0.7556 | 0.8889 | 0.5702 | 46.56 | 42.46 | 69.26 | 52895.1 (cold_bge_model_load) |
| `hybrid` | 0.6852 | 0.7185 | 0.8000 | 0.8444 | 0.6289 | 59.17 | 56.20 | 81.58 | 54.4 (already_loaded_components) |
| `hybrid_rerank` | 0.7481 | 0.8333 | 0.8222 | 0.9556 | 0.6331 | 590.96 | 579.71 | 904.97 | 3533.2 (cold_cross_encoder_load_only) |

## 3. Breakdown by Question Type

| Method | Question Type | Count | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | `conceptual` | 13 | 0.5769 | 0.6923 | 0.7692 | 0.9231 | 0.6090 |
| `bm25` | `factual` | 16 | 0.7292 | 0.7917 | 0.7500 | 0.8125 | 0.6548 |
| `bm25` | `technical` | 16 | 0.6094 | 0.7344 | 0.7500 | 0.8750 | 0.5950 |
| `dense` | `conceptual` | 13 | 0.6667 | 0.7436 | 0.8462 | 0.9231 | 0.7404 |
| `dense` | `factual` | 16 | 0.8438 | 0.8438 | 0.9375 | 0.9375 | 0.6406 |
| `dense` | `technical` | 16 | 0.4375 | 0.7188 | 0.5000 | 0.8125 | 0.3616 |
| `hybrid` | `conceptual` | 13 | 0.6282 | 0.7051 | 0.8462 | 0.9231 | 0.7051 |
| `hybrid` | `factual` | 16 | 0.7604 | 0.7917 | 0.8125 | 0.8750 | 0.6469 |
| `hybrid` | `technical` | 16 | 0.6562 | 0.6562 | 0.7500 | 0.7500 | 0.5490 |
| `hybrid_rerank` | `conceptual` | 13 | 0.5897 | 0.7692 | 0.6923 | 0.9231 | 0.5712 |
| `hybrid_rerank` | `factual` | 16 | 0.9375 | 0.9375 | 1.0000 | 1.0000 | 0.7208 |
| `hybrid_rerank` | `technical` | 16 | 0.6875 | 0.7812 | 0.7500 | 0.9375 | 0.5956 |

## 4. Unanswerable Question Score Separation (No Gemini)

Evaluated separately across the `7` unanswerable questions (excluded from Recall@K and MRR@10).

| Method | Answerable Top-1 (min / mean / max) | Unanswerable Top-1 (min / mean / max) | Unanswerable Avg (ms) |
| :--- | :---: | :---: | :---: |
| `bm25` | 20.9193 / 42.2769 / 66.6023 | 15.2144 / 18.7485 / 27.1288 | 17.57 |
| `dense` | 0.7031 / 0.8254 / 0.9126 | 0.6207 / 0.7071 / 0.7471 | 44.08 |
| `hybrid` | 0.0310 / 0.0325 / 0.0328 | 0.0164 / 0.0265 / 0.0313 | 56.81 |
| `hybrid_rerank` | 0.8479 / 4.9375 / 8.2247 | -7.4493 / -4.0676 / 3.8378 | 632.10 |

## 5. Measurement Methodology & Known Limitations

- **Warm-up isolation:** Each method executes warm-up query calls before steady-state timing begins so DB connections and lazily loaded models (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) do not inflate steady-state latency.
- **Component reuse attribution:** When sequential methods share already-loaded models (e.g., `hybrid` reusing BGE loaded by `dense`), the report classifies warm-up as `already_loaded_*` rather than falsely claiming cold-start load timing.
- **Single-page qrels ceiling:** Ground-truth chunks are audited against the single cited page in `benchmark.json`; valid passages paraphrased on uncited pages are not marked relevant.
- **Corpus scale:** BM25 runs in memory over 2,008 chunks on CPU alongside BGE/Cross-Encoder CPU inference; latency numbers reflect local CPU execution.
