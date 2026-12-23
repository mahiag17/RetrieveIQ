# Phase 5.2: Hybrid Retrieval with Reciprocal Rank Fusion (RRF)

This document describes hybrid retrieval in `backend/app/retrieval/hybrid.py`, which combines keyword search (`BM25Retriever`) and semantic vector search (`DenseRetriever`) using Reciprocal Rank Fusion (`reciprocal_rank_fusion`).

---

## 1. Why Hybrid Retrieval Is Useful

Research-paper questions mix exact technical terms with conceptual phrasing:

- **Exact acronyms, parameter names, and equations** (e.g., `BLEU`, `MaxSim`, `W_q`, `RoBERTa`, `d_model`) are best matched lexically.
- **Paraphrases and conceptual descriptions** (e.g., *"how does the model avoid recurrent bottlenecks?"*) rely on semantic similarity even when exact keywords differ.

Hybrid retrieval queries both signals independently and fuses their rankings so passages supported by either—or strongly by both—rise to the top.

---

## 2. BM25 vs. Dense Retrieval

| Dimension | `BM25Retriever` | `DenseRetriever` |
| :--- | :--- | :--- |
| **Signal** | Exact token frequency & IDF (`Okapi BM25`) | Semantic cosine similarity (`BAAI/bge-small-en-v1.5`) |
| **Index / Store** | In-memory BM25 over PostgreSQL `document_chunks` | Qdrant `retrieveiq_chunks` + PostgreSQL text hydration |
| **Strengths** | Acronyms, model/metric names, rare terms | Synonyms, conceptual questions, cross-phrasing |
| **Score scale** | Unbounded positive BM25 scores (e.g. `10.0–30.0`) | Cosine similarity in `[-1.0, 1.0]` |

Because raw BM25 scores and cosine similarity scores live on incompatible scales, directly adding or averaging raw scores is brittle without careful corpus-dependent calibration.

---

## 3. Reciprocal Rank Fusion (RRF)

**Reciprocal Rank Fusion** merges multiple ranked lists using only each item's 1-based rank position rather than raw scores. This avoids score-normalization issues across lexical and dense retrievers while rewarding passages ranked highly by both retrievers.

### Formula

For every unique chunk \(d\):

\[
\text{RRF\_score}(d) = \sum_{r \in \{\text{BM25}, \text{Dense}\}} \frac{1}{k + \text{rank}_r(d)}
\]

- \(\text{rank}_r(d)\): 1-based rank of chunk \(d\) in retriever \(r\) (e.g., `1`, `2`, `3`, ...).
- \(k\): positive smoothing constant (default `60`).

### Worked Example (`k = 60`)

Suppose:
- **BM25 returns:** `[c_bm25_top (rank 1), c_shared (rank 2)]`
- **Dense returns:** `[c_dense_top (rank 1), c_shared (rank 2)]`

Computed RRF scores:
- `c_shared`: \(\frac{1}{60 + 2} + \frac{1}{60 + 2} = \frac{2}{62} \approx 0.032258\) (**Rank 1**)
- `c_bm25_top`: \(\frac{1}{60 + 1} = \frac{1}{61} \approx 0.016393\) (**Rank 2**)
- `c_dense_top`: \(\frac{1}{60 + 1} = \frac{1}{61} \approx 0.016393\) (**Rank 3**)

A passage appearing near the top of both lists naturally outranks a single-signal top hit.

---

## 4. Deduplication Using `chunk_id`

`reciprocal_rank_fusion` uses `chunk_id` as the unique passage identity:

- If a chunk is retrieved by **both** BM25 and dense retrieval, it receives both rank contributions and appears **once** in the fused output.
- If either retriever contains duplicate `chunk_id` entries within its own list, only its highest-ranked occurrence in that list counts toward RRF.
- Original metadata (`chunk_id`, `doc_id`, `document_title`, `page`, `text`) is preserved intact without merging text across page boundaries, while `"score"` is set to the computed float RRF score.
- Deterministic tie-breaking orders equal-score ties by best single-list rank, then first-seen order.

---

## 5. Configuration and Usage

### Defaults & Parameters

- `DEFAULT_CANDIDATE_K = 20`: number of candidates fetched from each retriever (`candidate_k`).
- `DEFAULT_RRF_K = 60`: RRF smoothing constant (`rrf_k`).
- `default_top_k`: defaults to `settings.retrieval_top_k` (`5` by default).

### Example Usage

```python
from app.db.session import SessionLocal
from app.retrieval import BM25Retriever, DenseRetriever, HybridRetriever

hybrid = HybridRetriever(
    bm25_retriever=BM25Retriever(),
    dense_retriever=DenseRetriever(),
    default_top_k=5,
    candidate_k=20,
    rrf_k=60,
)

with SessionLocal() as db:
    passages = hybrid.retrieve(
        "How does Dense Passage Retrieval use encoders?",
        db_session=db,
        top_k=5,
        doc_id="dpr",  # optional filter forwarded to both retrievers
    )
```

### Error Handling

- Invalid parameters (`top_k <= 0`, `candidate_k <= 0`, `rrf_k <= 0`, booleans, blank `question`, or blank `doc_id`) raise `ValueError`.
- Runtime failures in `BM25Retriever` (`BM25RetrievalError`) or `DenseRetriever` (`DenseRetrievalError`) raise `HybridRetrievalError` rather than silently hiding retrieval outages.
- If one retriever returns `[]`, results from the other retriever are still scored and returned; if both return `[]`, `[]` is returned.

---

## 6. Testing Instructions

Run the hybrid retrieval unit tests (uses mocked/stubbed retrievers; no embedding downloads, Gemini calls, or live databases required):

```powershell
.\.venv\Scripts\python.exe -m unittest backend\tests\test_hybrid_retrieval.py -v
```

Run the complete backend test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```
