# RetrieveIQ — Embeddings & Qdrant Vector Store

This document describes Phase 3.2: generating 384-dimensional dense embeddings with `BAAI/bge-small-en-v1.5` and storing/searching them in Qdrant while keeping PostgreSQL as the single source of truth for chunk text.

## 1. Embedding Generation (`backend/app/retrieval/embedder.py`)

- **Model:** `BAAI/bge-small-en-v1.5` (Sentence Transformers)
- **Dimension:** `384` (`float32` NumPy arrays)
- **Normalization:** L2-normalized by default (`EMBEDDING_NORMALIZE=true`) so vectors work directly with cosine similarity.
- **Lazy Loading:** The SentenceTransformer model is **not** imported or downloaded when importing the module or instantiating `EmbeddingGenerator`; it loads only on the first call to `embed_documents()` or `embed_query()`.

### Why BGE Query and Document Encoding Differ

BGE retrieval models are trained asymmetrically:
- **Documents (`embed_documents`)** are encoded as raw chunk passages without a prefix.
- **Queries (`embed_query`)** prepend the retrieval instruction prefix:
  ```text
  Represent this sentence for searching relevant passages: 
  ```

Applying the prefix only to short search queries aligns them with longer passage embeddings in the model's shared semantic space.

## 2. Qdrant Vector Store (`backend/app/retrieval/vector_store.py`)

- **Collection:** `retrieveiq_chunks`
- **Vector Size:** `384`
- **Distance Metric:** `Cosine`
- **Safety Check:** `ensure_collection()` creates the collection if absent. If it already exists with a mismatched vector dimension or distance metric, it raises `IncompatibleCollectionError` rather than deleting or mutating existing data.
- **Deterministic Point IDs:** Each Phase 2 `chunk_id` maps deterministically to a UUIDv5 Qdrant point ID via `chunk_id_to_point_id(chunk_id)`.

### Why Vectors Live in Qdrant and Chunk Text Stays in PostgreSQL

- **Qdrant** is optimized for fast approximate nearest-neighbor (ANN) vector search over dense embeddings.
- **PostgreSQL** is RetrieveIQ's authoritative source of truth for document metadata, exact chunk text, conversations, and citations.
- Each Qdrant payload stores **only** the minimal retrieval link metadata:
  - `chunk_id` (exact Phase 2 identifier)
  - `doc_id`
  - `page` (1-based physical PDF page number)

Full chunk text is intentionally **not** duplicated in Qdrant. After similarity search returns top-`k` `chunk_id`s, the retrieval pipeline fetches exact text from PostgreSQL's `document_chunks` table.

## 3. Configuration

All settings are configured via environment variables (see `.env.example`) and loaded through `backend/app/config.py`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `QDRANT_HOST` | `localhost` | Qdrant hostname |
| `QDRANT_PORT` | `6333` | Qdrant HTTP port |
| `QDRANT_GRPC_PORT` | `6334` | Qdrant gRPC port |
| `QDRANT_COLLECTION_NAME` | `retrieveiq_chunks` | Qdrant collection name |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Sentence Transformers model ID |
| `EMBEDDING_DIMENSION` | `384` | Expected vector dimension |
| `EMBEDDING_BATCH_SIZE` | `32` | Batch size for encoding |
| `EMBEDDING_DEVICE` | `cpu` | PyTorch/Sentence Transformers device |
| `EMBEDDING_NORMALIZE` | `true` | Whether to L2-normalize vectors |
| `EMBEDDING_QUERY_PREFIX` | `"Represent this sentence for searching relevant passages: "` | BGE query instruction prefix |

## 4. Usage Example

```python
from app.retrieval import EmbeddingGenerator, QdrantVectorStore

embedder = EmbeddingGenerator()
store = QdrantVectorStore()
store.ensure_collection()

chunks = [
    {
        "chunk_id": "colbert_p0002_c0000_bfdb2f13b05c",
        "doc_id": "colbert",
        "page": 2,
        "text": "Late interaction combines fine-grained matching with offline indexing.",
    }
]
doc_vectors = embedder.embed_documents([c["text"] for c in chunks])
store.upsert_chunks(chunks, doc_vectors)

query_vec = embedder.embed_query("How does ColBERT handle offline indexing?")
hits = store.search(query_vec, top_k=5)
```

## 5. Running Tests

Ordinary unit tests mock the model and Qdrant client and require no model downloads or running services:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```

To also run the optional live Qdrant round-trip test against the Docker container (uses and deletes a temporary collection):

```powershell
$env:RUN_QDRANT_INTEGRATION_TESTS = "1"
.\.venv\Scripts\python.exe -m unittest -v backend\tests\test_vector_store.py
Remove-Item Env:RUN_QDRANT_INTEGRATION_TESTS
```
