# 01 — RAG at Scale

"Chat with your PDFs" built to break at scale — 100% local and open-source using **Ollama** (`qwen2.5:7b-instruct` + `nomic-embed-text`) and **Qdrant** (`v1.21.0`).

## What This Project Tests

1. **Fixed vs. Semantic Chunking**: Compares 512-token fixed windows (64-token overlap, `tiktoken` `cl100k_base` approximation) against sentence-level semantic chunking (merging adjacent sentences while cosine similarity stays >= 0.75, capped at 512 tokens).
2. **Pre-Filtered Document-Level ACLs**: Every chunk stores `doc_id`, `owner_id`, and `allowed_users[]` with Qdrant `KEYWORD` payload indexes. Retrieval enforces ACLs inside Qdrant's HNSW search via `query_filter` — never post-filtered in Python.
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

## Hardware & Measurement Note

- **Host:** CPU-only Linux host (8-core Xeon, 15 GB RAM, no GPU).
- **Contention caveat:** An unrelated background process on the shared host used ~1 CPU core during these runs; all latency and ingest numbers are raw, unmodified CPU measurements under that load.
- **Chunking comparison scope:** Because full 50-question CPU evaluation takes ~50–60 minutes per scale (plus ~52 minutes for 5,000-doc ingest), `fixed` chunking is benchmarked across all three scales (100 / 1,000 / 5,000 docs), and `semantic` vs. `fixed` chunking is compared head-to-head at 1,000 docs.

## Benchmark Results (CPU-Only)

| Documents | Chunking | Chunks | Ingest (s) | Recall@5 | Exact Acc | Qwen Judge Acc | Refusal Acc | Hallucination Rate | Retrieval p95 (ms) | E2E p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | fixed | 100 | 67.5 | 100.0% | 100.0% | 97.5% | 100.0% | 0.0% | 1239.8 | 173.6 |
| 1,000 | fixed | 1,000 | 733.2 | 97.5% | 97.5% | 97.5% | 100.0% | 0.0% | 1216.2 | 65.2 |
| 5,000 | fixed | 5,000 | 3094.4 | _TBD — 5k QA running_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 1,000 | semantic | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Charts

![Recall@5 and Hallucination Rate vs. Document Scale](./results/recall_and_hallucination_vs_scale.png)

![Retrieval and End-to-End Latency vs. Document Scale](./results/latency_vs_scale.png)

All raw CSVs and metadata are stored in [`./results`](./results).

## What Broke at Scale & How I Fixed It

### 1. CPU Generation Hit HTTP 180s Timeout (`httpx.ReadTimeout`)
- **What broke:** With top-5 chunks (~1,800 prompt tokens) on CPU-only `qwen2.5:7b-instruct`, end-to-end generation spiked past the initial `180s` HTTP client timeout and crashed the evaluation mid-run (even on the 100-doc corpus, p95 E2E reached `173.6s`). In addition, using a smaller `num_ctx` (512) for the LLM judge than for generation (2048) forced Ollama to reload the KV cache between calls (~17.9s judge latency).
- **Fix:** Raised `RAG_HTTP_TIMEOUT_S` default to `600s`, capped generation output with `num_predict=64` and a concise one-sentence instruction, and kept `num_ctx=2048` uniform across generation and judging.
- **Measured result:** Zero timeout crashes across full 50-question runs; at 1,000 docs, E2E p50 dropped to `51.1s` and E2E p95 dropped to `65.2s` (down from `173.6s` p95 at 100 docs).

### 2. Linear CPU Ingestion Bottleneck (67.5s -> 733.2s -> 3,094.4s)
- **What broke:** Embedding 100 / 1,000 / 5,000 documents with `nomic-embed-text` on CPU scaled linearly: `67.5s` (100 docs) -> `733.2s` (1k docs) -> `3,094.4s` (~51.6 min for 5k docs), making unbatched or repeated re-indexing painful.
- **Fix & measurement:** _TBD — running ingest-only batching benchmark (`batch_size` 1 vs. 32 vs. 64) on 1k docs after 5k QA completes._

### 3. Dense-Only Recall@5 Dilution on Exact Identifiers
- **What broke:** At 1,000 docs, Recall@5 slipped from `100.0%` (40/40) to `97.5%` (39/40): query `q_31` (asking for `Cobalt Freight` firmware protocol on `PRJ-1510`, gold doc `doc_0031`) retrieved 5 other `Cobalt Freight` documents (`doc_0951, doc_0471, doc_0311, doc_0011, doc_0791`) because boilerplate prose diluted the single needle sentence in dense embeddings. Notably, the generator refused cleanly (`0.0%` hallucination) rather than guessing.
- **Fix & measurement:** _TBD — running two-stage hybrid lexical+dense reranking (`top-20 -> rerank -> top-5`) and Qdrant payload-index pre-filter benchmark on the 5k collection after 5k QA completes._

## How to Run Locally

### 1. Start Qdrant and Ollama

```bash
docker compose up -d
```

(If running Ollama natively on `http://localhost:11434`, start only Qdrant via `docker compose up -d qdrant`.)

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
# Quick smoke run (100 docs, fixed chunking, 5 questions):
python scripts/evaluate.py --scales 100 --strategies fixed --limit 5

# Full benchmark across scales with incremental persistence and resume:
python scripts/evaluate.py --scales 100 1000 5000 --strategies fixed --merge-existing --resume
python scripts/evaluate.py --scales 1000 --strategies semantic --merge-existing --resume
```

### 7. Optional: Run the FastAPI service

```bash
PYTHONPATH=src uvicorn rag.api:app --host 0.0.0.0 --port 8000
```
