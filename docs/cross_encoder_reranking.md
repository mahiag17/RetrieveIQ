# Phase 5.3: Cross-Encoder Reranking

This document describes the standalone cross-encoder reranking module implemented in `backend/app/retrieval/reranker.py` using `sentence-transformers` `CrossEncoder`.

---

## 1. What Cross-Encoder Reranking Is

A **cross-encoder** jointly encodes a query and a candidate passage together (`[CLS] question [SEP] passage [SEP]`) through full self-attention layers before predicting a scalar relevance logit. Because every token in the question attends directly to every token in the passage, cross-encoders produce significantly more accurate relevance rankings than lexical matching or independent vector similarity alone.

---

## 2. Bi-Encoder Dense Retrieval vs. Cross-Encoder Reranking

| Aspect | Bi-Encoder (`DenseRetriever`) | Cross-Encoder (`CrossEncoderReranker`) |
| :--- | :--- | :--- |
| **Encoding** | Encodes query and chunks independently into 384-d vectors | Jointly encodes `(question, passage_text)` pairs |
| **Offline Indexing** | Yes — chunk vectors precomputed in Qdrant | No — requires query at inference time |
| **Cost per Query** | Fast ANN search across thousands of chunks | Neural forward pass per `(question, candidate)` pair |
| **Accuracy** | Strong semantic recall | High fine-grained precision over top candidates |

---

## 3. Why Hybrid + RRF Runs Before Reranking

Scoring all 2,008+ chunks in PostgreSQL with a cross-encoder on every request would be slow. Instead, RetrieveIQ uses a two-stage pipeline:

1. **Stage 1 (Candidate Generation):** `HybridRetriever` runs fast `BM25Retriever` + `DenseRetriever` searches and merges their pools with Reciprocal Rank Fusion (`candidate_k=20`, `rrf_k=60`) to assemble high-recall candidates combining exact keywords and semantic matches.
2. **Stage 2 (Precision Reranking):** `CrossEncoderReranker` scores only that compact candidate list and selects the top-k passages most directly answering the question.

---

## 4. Model Selection & Lazy Loading Behavior

- **Default Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`DEFAULT_RERANKER_MODEL_NAME`)
- **Defaults:** `batch_size=16` (`DEFAULT_RERANKER_BATCH_SIZE`), `max_length=512` (`DEFAULT_RERANKER_MAX_LENGTH`), `device=None`
- **Lazy Initialization:** Importing `reranker.py` or instantiating `CrossEncoderReranker(...)` does **not** import/download weights or allocate model memory.
- **Single Initialization:** On the first non-empty `rerank(...)` call, `_load_model()` initializes the model once under a `threading.RLock()` and caches it on the instance (`is_loaded == True`). Empty passage lists (`[]`) return `[]` without triggering model loading.
- **Dependency Injection:** `model_loader` can be passed to inject fake/mock models in offline unit tests.

---

## 5. Input / Output Format & Immutability

### Input
`CrossEncoderReranker.rerank(question, passages, *, top_k=None)`:
- `question`: non-empty string.
- `passages`: sequence of `RetrievedPassage` dictionaries (compatible directly with `HybridRetriever.retrieve(...)`) containing `chunk_id`, `doc_id`, `document_title`, `page`, and non-empty `text`.
- `top_k`: optional positive integer; if `None`, returns all reranked candidates.

### Output
Returns a new list of `RetrievedPassage` dictionaries:
- Preserves `chunk_id`, `doc_id`, `document_title`, `page`, `text` (and any extra metadata keys via deep copy).
- Sets `"score"` to the float cross-encoder relevance score on the returned copies.
- Never mutates the caller's original `passages` sequence or candidate dictionaries.

---

## 6. Scoring, Ranking & Error Handling

- Constructs pairs `[(question, passage["text"]), ...]` and invokes `model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)`.
- Supports `(N,)` and `(N, 1)` numeric score arrays.
- Sorts descending by cross-encoder score with deterministic tie-breaking by original candidate index (`(-score, original_index)`).
- Raises `RerankerConfigurationError` (`ValueError` subclass) on invalid constructor settings, empty/non-string `question`, or invalid `top_k`.
- Raises `RerankingError` (`RuntimeError` subclass) on malformed passages, missing/blank passage text, model loading errors, inference exceptions, wrong score shapes, or `NaN`/`Inf` scores.

---

## 7. Running the Tests

Run the offline cross-encoder reranker tests:

```powershell
.\.venv\Scripts\python.exe -m unittest backend\tests\test_reranker.py -v
```

Run the complete backend test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```

---

## 8. Limitations

- **Inference latency:** Cross-encoder latency grows linearly with candidate count (`O(N)` transformer forward passes), especially on CPU. Keep candidate pools modest (e.g., 10–30 passages from Hybrid + RRF).
- **Sequence truncation:** `max_length=512` tokens applies to the combined `(question, passage)` pair; very long questions + chunks may be truncated at the tail by the tokenizer.
- **Standalone phase:** In Phase 5.3, `CrossEncoderReranker` is standalone and is not yet wired into `/chat` or a unified retrieval dispatcher.
