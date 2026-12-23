# Phase 5.1: BM25 Keyword Retrieval

This document describes the standalone BM25 keyword retrieval module implemented in `backend/app/retrieval/bm25_index.py` using `rank-bm25` (`BM25Okapi`) over PostgreSQL chunk records.

---

## 1. What BM25 Is

**Okapi BM25** (Best Matching 25) is a lexical, bag-of-words ranking function used in information retrieval to score passages by how well their exact terms match a query:

- **Term Frequency (TF) saturation:** Repeated occurrences of a query term inside a passage increase its score, with diminishing returns controlled by `k1` (default `1.5`).
- **Inverse Document Frequency (IDF):** Rare technical terms (e.g., `MaxSim`, `BERT`, `RoBERTa`) carry higher weight than common words appearing across many chunks.
- **Document length normalization:** Scores are normalized against average chunk length in the corpus using `b` (default `0.75`).

Unlike dense vector retrieval (`DenseRetriever`), BM25 performs exact lexical matching without embeddings or neural inference, making it strong on acronyms, model names, equations, symbols, and exact terminology.

---

## 2. Tokenization

Both indexed chunks and incoming queries pass through the same `tokenize_text(text: str) -> list[str]` function:

1. Rejects non-string inputs with `TypeError` (returns `[]` for `""`).
2. Lowercases the text (`text.lower()`).
3. Extracts contiguous ASCII alphanumeric tokens via `_TOKEN_RE = re.compile(r"[a-z0-9]+")`.

This splits punctuation and compound separators consistently—for example, `"Multi-Head Self-Attention (k=8, BM25)!"` tokenizes to `["multi", "head", "self", "attention", "k", "8", "bm25"]`. A custom `tokenizer` callable can also be injected into `BM25Retriever` for testing or future extensions.

---

## 3. How the Index Is Constructed

`BM25Retriever` builds its in-memory index directly from PostgreSQL without re-reading PDFs:

1. Queries `document_chunks` joined with `documents` ordered deterministically by `(doc_id, page, chunk_id)`:
   - `chunk_id`
   - `doc_id`
   - `page` (1-based PDF page number)
   - `text`
   - `Document.title` (`document_title`)
2. Filters out any empty text or invalid page (`< 1`) rows while keeping every chunk anchored to its single source page (`never` merges text across page boundaries).
3. Tokenizes each chunk's text and constructs `BM25Okapi(tokenized_corpus, k1=1.5, b=0.75)`.
4. Stores lightweight `_IndexedChunk` entries aligned with the BM25 corpus indices alongside a corpus signature `(COUNT(chunk_id), MAX(created_at))`.

PostgreSQL remains the single source of truth for chunk text and metadata.

---

## 4. Querying and Ranking

When `BM25Retriever.retrieve(question, db_session=None, *, top_k=None, doc_id=None, auto_refresh=True)` is called:

1. Validates that `question` is a non-empty string, `top_k` is a positive integer (defaulting to `settings.retrieval_top_k`), and any `doc_id` filter is a non-empty string.
2. Ensures the index is built and up to date via `_ensure_fresh_index(...)`.
3. Tokenizes the query with the same tokenizer; returns `[]` if the query produces no tokens or the corpus is empty.
4. Applies optional `doc_id` filtering across aligned in-memory indices.
5. Restricts candidate chunks to those containing at least one query token (`doc_freqs` check) so zero-overlap chunks never pad `top_k` results even on small corpora.
6. Scores matching chunks with `BM25Okapi.get_batch_scores(...)`, sorts by descending BM25 `score` (with deterministic index tie-breaking), slices to `top_k`, and returns `RetrievedPassage` dictionaries:

```python
{
    "chunk_id": str,
    "doc_id": str,
    "document_title": str,
    "page": int,
    "text": str,
    "score": float,
}
```

---

## 5. Index Rebuilding and Staleness Protection

- **Manual rebuild:** Call `retriever.build_index()` or `retriever.rebuild()` (optionally passing an existing SQLAlchemy `Session`) to force a full reload from PostgreSQL.
- **Automatic freshness check:** By default (`auto_refresh=True`), `retrieve()` executes a lightweight aggregate query `(COUNT(chunk_id), MAX(created_at))` against `document_chunks`. If chunks were added or removed since the last build, `BM25Retriever` automatically rebuilds before scoring.
- **Empty-corpus reset:** Rebuilding against an empty `document_chunks` table clears previously cached in-memory entries and sets `is_built = True`, `corpus_size = 0`.
- **Thread safety:** Index reads and swaps are protected with a `threading.RLock`.

---

## 6. Running the Tests

Run only the BM25 unit tests (uses isolated in-memory SQLite and mocked DB failures; no model downloads or Gemini API calls):

```powershell
.\.venv\Scripts\python.exe -m unittest backend\tests\test_bm25_index.py -v
```

Run the complete backend test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```

---

## 7. Limitations of Keyword-Based Retrieval

- **No semantic matching:** Synonym or paraphrase queries (e.g., `"neural attention"` vs. `"self-attention weights"`) fail unless overlapping terms appear verbatim.
- **ASCII alphanumeric tokenization:** `_TOKEN_RE = re.compile(r"[a-z0-9]+")` ignores non-alphanumeric mathematical operators (`∑`, `α`) and splits hyphenated or punctuation-separated tokens.
- **No stemming or lemmatization:** Morphological variants (e.g., `"retrieving"` vs. `"retrieval"`) are treated as distinct terms.
- **Signature granularity on in-place edits:** Automatic staleness detection checks `(COUNT(chunk_id), MAX(created_at))`. If chunk text is mutated in place without changing row count or `created_at`, call `rebuild()` explicitly.
- **Process-local memory:** The BM25 index lives in Python process memory and is designed to be rebuilt from PostgreSQL per worker process.
