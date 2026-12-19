# RetrieveIQ — Benchmark Corpus Documentation

This document describes the Phase 1 research paper benchmark corpus used to evaluate retrieval accuracy, citation precision, and abstention on unanswerable queries.

## 1. Selected Research Papers

All 9 papers were downloaded directly from arXiv and stored in `backend/data/papers/` using consistent `doc_id` identifiers and filenames.

| `doc_id` | Filename | Title | Authors | Year | Pages | Source |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `attention_is_all_you_need` | `attention_is_all_you_need.pdf` | Attention Is All You Need | Vaswani et al. | 2017 | 15 | https://arxiv.org/pdf/1706.03762.pdf |
| `bert` | `bert.pdf` | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | Devlin et al. | 2018 | 16 | https://arxiv.org/pdf/1810.04805.pdf |
| `gpt3` | `gpt3.pdf` | Language Models are Few-Shot Learners | Brown et al. | 2020 | 75 | https://arxiv.org/pdf/2005.14165.pdf |
| `rag` | `rag.pdf` | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | Lewis et al. | 2020 | 19 | https://arxiv.org/pdf/2005.11401.pdf |
| `sentence_bert` | `sentence_bert.pdf` | Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks | Reimers & Gurevych | 2019 | 11 | https://arxiv.org/pdf/1908.10084.pdf |
| `dpr` | `dpr.pdf` | Dense Passage Retrieval for Open-Domain Question Answering | Karpukhin et al. | 2020 | 13 | https://arxiv.org/pdf/2004.04906.pdf |
| `colbert` | `colbert.pdf` | ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT | Khattab & Zaharia | 2020 | 10 | https://arxiv.org/pdf/2004.12832.pdf |
| `lora` | `lora.pdf` | LoRA: Low-Rank Adaptation of Large Language Models | Hu et al. | 2021 | 26 | https://arxiv.org/pdf/2106.09685.pdf |
| `resnet` | `resnet.pdf` | Deep Residual Learning for Image Recognition | He et al. | 2015 | 12 | https://arxiv.org/pdf/1512.03385.pdf |

## 2. Benchmark Statistics & Question Distribution

- **Total Questions:** 52
- **Answerable Questions:** 45
- **Unanswerable Questions:** 7

### Breakdown by Question Type

| Question Type | Count |
| :--- | :---: |
| `factual` | 16 |
| `technical` | 16 |
| `conceptual` | 13 |
| `unanswerable` | 7 |

### Distribution Across Papers

| `doc_id` | Question Count | Question IDs |
| :--- | :---: | :--- |
| `attention_is_all_you_need` | 5 | `q_001` – `q_005` |
| `bert` | 5 | `q_006` – `q_010` |
| `gpt3` | 5 | `q_011` – `q_015` |
| `rag` | 5 | `q_016` – `q_020` |
| `sentence_bert` | 5 | `q_021` – `q_025` |
| `dpr` | 5 | `q_026` – `q_030` |
| `colbert` | 5 | `q_031` – `q_035` |
| `lora` | 5 | `q_036` – `q_040` |
| `resnet` | 5 | `q_041` – `q_045` |
| *Unanswerable (no paper)* | 7 | `q_046` – `q_052` |

## 3. Benchmark JSON Structure

The benchmark file at `backend/data/benchmark.json` is validated against `backend/data/benchmark.schema.json` (JSON Schema Draft 2020-12).

Top-level keys:
- `version`: Semantic version string (`"1.0.0"`).
- `documents`: List of document metadata objects (`doc_id`, `title`, `filename`, `source_url`, `arxiv_id`, `authors`, `year`, `page_count`).
- `questions`: List of benchmark question objects using two mutually exclusive schemas:

### Answerable Question Object (`is_answerable: true`)
- `question_id`: Unique ID (`q_001`..`q_045`).
- `question`: Question text.
- `is_answerable`: `true`.
- `question_type`: One of `factual`, `conceptual`, or `technical`.
- `section`: Paper section where the evidence appears.
- `expected_answer`: Reference answer grounded in the paper.
- `doc_id`: Matching document identifier in `documents`.
- `page_number`: 1-based physical PDF page number.
- `supporting_evidence`: Verbatim passage copied from `page_number` of `doc_id`.

### Unanswerable Question Object (`is_answerable: false`)
- `question_id`: Unique ID (`q_046`..`q_052`).
- `question`: Question text.
- `is_answerable`: `false`.
- `question_type`: `"unanswerable"`.
- `unanswerable_reason`: Short explanation of why none of the corpus papers can answer the question.
- No `doc_id`, `page_number`, `expected_answer`, or `supporting_evidence` fields are permitted.

## 4. Validation Instructions

Run the validation script from the repository root using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe backend\scripts\validate_benchmark.py
```

The validator verifies:
1. JSON syntax and strict compliance with `backend/data/benchmark.schema.json`.
2. Unique `doc_id` and `question_id` values.
3. Existence, readability, and exact page counts of all PDFs in `backend/data/papers/`.
4. Valid 1-based `page_number` bounds (`1 <= page_number <= page_count`).
5. Complete required fields for answerable questions and absence of document/page fields on unanswerable questions.
6. Verbatim presence of every `supporting_evidence` excerpt on the cited PDF page (after whitespace, ligature, and line-break hyphenation normalization).
7. Question count bounds (40–50 answerable, 5–10 unanswerable) and coverage across every document.
