# Phase 5.4: Unified Retrieval Dispatcher

This document explains `RetrievalDispatcher` in `backend/app/retrieval/dispatcher.py`, which provides a single uniform interface across all four retrieval strategies in RetrieveIQ.

---

## 1. Why the Dispatcher Exists

RetrieveIQ supports four progressive retrieval strategies across Phases 4 and 5:

1. Lexical keyword search (`BM25Retriever`)
2. Semantic vector search (`DenseRetriever`)
3. Combined RRF fusion (`HybridRetriever`)
4. Two-stage Hybrid + Cross-Encoder reranking (`HybridRetriever` -> `CrossEncoderReranker`)

`RetrievalDispatcher` decouples callers (such as evaluation harnesses or future `/chat` integration) from individual retriever wiring while preserving each strategy's exact scoring semantics and chunk provenance.

---

## 2. Supported Retrieval Methods

Defined by `RetrievalMethod(str, Enum)`:

| Value | Behavior | Score Semantics |
| :--- | :--- | :--- |
| `"bm25"` (`RetrievalMethod.BM25`) | Delegates to `BM25Retriever.retrieve` | Okapi BM25 relevance score |
| `"dense"` (`RetrievalMethod.DENSE`) | Delegates to `DenseRetriever.retrieve` | Cosine similarity score |
| `"hybrid"` (`RetrievalMethod.HYBRID`) | Delegates to `HybridRetriever.retrieve` with RRF | Reciprocal Rank Fusion score |
| `"hybrid_rerank"` (`RetrievalMethod.HYBRID_RERANK`) | Runs `HybridRetriever`, then `CrossEncoderReranker.rerank` | Cross-encoder logit score |

Method matching strips surrounding whitespace and is case-insensitive (`"BM25"` resolves to `RetrievalMethod.BM25`). Unknown names raise `UnknownRetrievalMethodError` (a subclass of both `RetrievalDispatcherError` and `ValueError`).

---

## 3. Common API & Usage

```python
from app.db.session import SessionLocal
from app.retrieval import RetrievalDispatcher, RetrievalMethod

dispatcher = RetrievalDispatcher()

with SessionLocal() as db_session:
    passages = dispatcher.retrieve(
        method=RetrievalMethod.HYBRID_RERANK,  # or "bm25", "dense", "hybrid", "hybrid_rerank"
        question="How does DPR retrieve passages?",
        db_session=db_session,
        top_k=5,
        candidate_k=20,
        doc_id=None,
    )
```

Every strategy returns `list[RetrievedPassage]`, preserving `chunk_id`, `doc_id`, `document_title`, `page`, and `text`. Optional `doc_id` filtering is normalized and forwarded to the underlying retrievers.

---

## 4. Dependency Injection & Default Wiring

```python
RetrievalDispatcher(
    bm25_retriever=None,
    dense_retriever=None,
    hybrid_retriever=None,
    reranker=None,
    *,
    default_top_k=None,
    default_candidate_k=20,
)
```

- **Default construction:** Instantiates `BM25Retriever`, `DenseRetriever`, `HybridRetriever`, and `CrossEncoderReranker` using project configuration (`settings.retrieval_top_k`).
- **Shared instances:** By default, `HybridRetriever` is wired with the same `bm25_retriever` and `dense_retriever` instances held by the dispatcher so indexes and models are never duplicated.
- **Testability:** Any subset of components can be injected with mocks/fakes in unit tests.

---

## 5. How `hybrid_rerank` Works Internally

1. Computes `effective_candidate_k = max(candidate_k, top_k)` so the hybrid stage never pre-truncates candidates to a smaller `top_k` before reranking.
2. Calls `self.hybrid_retriever.retrieve(question, db_session=db_session, top_k=effective_candidate_k, candidate_k=effective_candidate_k, doc_id=doc_id)`.
3. If the candidate list is empty, returns `[]` immediately without invoking or loading the cross-encoder.
4. Otherwise delegates candidates to `self.reranker.rerank(question, candidates, top_k=top_k)`, returning a new list of reranked `RetrievedPassage` records without mutating the original candidate dicts.

---

## 6. Lazy Model Loading & Error Handling

- **Lazy loading:** Creating `RetrievalDispatcher()` never loads `BAAI/bge-small-en-v1.5` or `cross-encoder/ms-marco-MiniLM-L-6-v2`. Calling `bm25` or receiving empty hybrid candidates leaves the cross-encoder unloaded (`reranker.is_loaded == False`). Repeated calls reuse the same component instances.
- **Validation:** Blank `question`, blank `doc_id`, or non-positive/boolean `top_k` and `candidate_k` raise `ValueError`. Unknown methods raise `UnknownRetrievalMethodError`.
- **Failure isolation:** Component errors (`BM25RetrievalError`, `DenseRetrievalError`, `HybridRetrievalError`, `RerankingError`, or unexpected exceptions) are wrapped in `RetrievalDispatcherError` with the underlying cause chained.

---

## 7. Running the Tests

```powershell
.\.venv\Scripts\python.exe -m unittest backend\tests\test_retrieval_dispatcher.py -v
```

Complete backend suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```
