# 01 — RAG at Scale

"Chat with your PDFs" built to break at scale — 100% local and open-source using **Ollama** (`qwen2.5:7b-instruct` + `nomic-embed-text`) and **Qdrant**.

## What This Project Tests

1. **Fixed vs. Semantic Chunking**: Compares 512-token fixed windows (64-token overlap, `tiktoken` `cl100k_base` approximation) against sentence-level semantic chunking (merging adjacent sentences while cosine similarity stays >= 0.75, capped at 512 tokens).
2. **Pre-Filtered Document-Level ACLs**: Every chunk stores `doc_id`, `owner_id`, and `allowed_users[]` with Qdrant keyword payload indexes. Retrieval enforces ACLs inside Qdrant's HNSW search via `query_filter` — never post-filtered in Python.
3. **Synthetic Scale Stress Test**: Reproducible 100 / 1,000 / 5,000 document corpora with 40 identical needle facts embedded across all three scales plus 10 intentionally unanswerable questions.
4. **"I Don't Know" Refusal Gate**: Strict system prompt requiring an exact refusal string (`"I don't know based on the provided documents."`) when context is insufficient, evaluated for hallucination rate.

## Architecture

```mermaid
flowchart LR
    PDF[PDF / Text Docs] --> INGEST[Ingestion & Chunking<br/>Fixed 512-tok vs. Semantic]
    INGEST --> EMB1[Ollama nomic-embed-text<br/>Batched /api/embed]
    EMB1 --> QDRANT[(Qdrant Vector DB<br/>Payload Index: allowed_users, doc_id)]

    USER[User Query + user_id<br/>alice / bob / admin] --> ACL[ACL Filter Builder<br/>Fail-Closed Pre-Filter]
    USER --> EMB2[Ollama nomic-embed-text]
    ACL --> QDRANT
    EMB2 --> QDRANT
    QDRANT --> CTX[Top-5 Authorized Chunks]
    CTX --> LLM[Ollama qwen2.5:7b-instruct<br/>Strict Refusal System Prompt]
    LLM --> OUT[Cited Answer or Exact Refusal]
```

## Benchmark Results (CPU-Only: 8-core Xeon, 15 GB RAM)

> **Note:** Real numbers will be populated here after running `scripts/evaluate.py`. No synthetic or estimated metrics are committed.

| Documents | Chunking | Recall@5 | Retrieval Latency (p95) | E2E Latency (p95) | Hallucination Rate |
| --- | --- | --- | --- | --- | --- |
| 100 | fixed | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ |
| 100 | semantic | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ |
| 1,000 | fixed | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ |
| 1,000 | semantic | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ |
| 5,000 | fixed | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ |
| 5,000 | semantic | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ | _TBD — run evaluate.py_ |

Generated CSVs and PNG charts (`recall_and_hallucination_vs_scale.png`, `latency_vs_scale.png`) are saved to [`./results`](./results).

## What Broke at Scale & How I Fixed It

_TBD — will be populated with concrete observations from the 100 / 1,000 / 5,000 document benchmark runs._

## How to Run Locally

### 1. Start Qdrant and Ollama

```bash
docker compose up -d
```

(If running Ollama and Qdrant natively instead of Docker, ensure Qdrant listens on `http://localhost:6333` and Ollama on `http://localhost:11434`, or override `QDRANT_URL` and `OLLAMA_HOST`.)

### 2. Pull the local models

```bash
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

### 3. Create the Python 3.13 environment

```bash
uv venv -p 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 4. Generate synthetic datasets (100 / 1k / 5k docs + 50 Q&A pairs)

```bash
python scripts/generate_dataset.py
```

### 5. Run ACL tests

```bash
pytest -v tests/test_acl.py
```

### 6. Run the scale evaluation benchmark

```bash
# Quick smoke run (100 docs, fixed chunking, 10 questions):
python scripts/evaluate.py --scales 100 --strategies fixed --limit 10

# Full benchmark across all scales and both chunking strategies:
python scripts/evaluate.py
```

### 7. Optional: Run the FastAPI service

```bash
PYTHONPATH=src uvicorn rag.api:app --host 0.0.0.0 --port 8000
```
