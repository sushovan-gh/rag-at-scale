# RAG at Scale

[![CI](https://github.com/sushovan-gh/rag-at-scale/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/rag-at-scale/actions/workflows/ci.yml) ![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama&logoColor=white) ![Qdrant](https://img.shields.io/badge/Qdrant-v1.21.0-DC244C) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white) ![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9) ![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

![RAG at Scale: dense Recall@5 was 100% at 100 documents, 97.5% at 1,000 and 90% at 5,000; hybrid reranking restored 100% at 5,000, with 0% hallucination on unanswerable questions.](docs/assets/hero.png)

> Part of my [AI engineering portfolio](https://github.com/sushovan-gh).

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
    QDRANT --> CTX[Top-5 Authorized Chunks<br/>Optional Hybrid Rerank k=50]
    CTX --> LLM[Ollama qwen2.5:7b-instruct<br/>Strict Refusal System Prompt]
    LLM --> OUT[Cited Answer or Exact Refusal]
```

## Hardware & Measurement Note

- **Host:** CPU-only Linux host (8-core Xeon, 15 GB RAM, no GPU).
- **Contention caveat:** An unrelated background process on the shared host used ~1 CPU core during these runs; all latency and ingest timings are raw, unmodified CPU measurements under that load.
- **Evaluation scope:** Full 50-question end-to-end evaluation (40 answerable + 10 unanswerable, with local `qwen2.5:7b-instruct` generation and LLM-as-judge) was run at 100, 1,000, and 5,000 documents for `fixed` chunking. Because semantic chunking at 1,000 docs alone required 56.6 minutes of CPU ingestion (9,040 chunks), `semantic` vs. `fixed` chunking was compared head-to-head on retrieval-only Recall@5, chunk count, ingest time, and retrieval latency at 1,000 docs.

## Benchmark Results (CPU-Only)

### Scale Curve — Fixed 512-Token Chunking (50 Questions per Scale)

Source: [`results/summary.csv`](./results/summary.csv)

| Documents | Chunks | Ingest (s) | Recall@5 | Exact Acc | Qwen Judge Acc | Refusal Acc | Hallucination Rate | Retrieval p50 / p95 (ms) | E2E p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 100 | 67.5 | 100.0% | 100.0% | 97.5% | 100.0% | 0.0% | 599.1 / 1239.8 | 65.7 / 173.6 |
| 1,000 | 1,000 | 733.2 | 97.5% | 97.5% | 97.5% | 100.0% | 0.0% | 311.3 / 1216.2 | 51.1 / 65.2 |
| 5,000 | 5,000 | 3094.4 | 90.0% | 90.0% | 87.5% | 100.0% | 0.0% | 635.1 / 1216.5 | 59.9 / 80.8 |

*Note on the 2.5pp gap between Exact Acc and Qwen Judge Acc at 100 and 5,000 docs: the local 7B judge occasionally marked a verbatim-correct answer as FAIL for including extra context from the source document — illustrating why pairing deterministic exact-match with an LLM judge is essential.*

### Fixed vs. Semantic Chunking at 1,000 Documents (Retrieval-Only, 40 Answerable Qs)

Source: [`results/chunking_comparison_1000.csv`](./results/chunking_comparison_1000.csv)

| Strategy | Chunks | Avg Chunks / Doc | Ingest Time (s) | Dense Recall@5 | Hybrid (k=50) Recall@5 | Retrieval p50 / p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| fixed (512 tok) | 1,000 | 1.00 | 733.2 | 97.5% (39/40) | 100.0% (40/40) | 57.7 / 924.8 |
| semantic (sim >= 0.75) | 9,040 | 9.04 | 3396.8 | 100.0% (40/40) | 100.0% (40/40) | 93.1 / 961.7 |

**Takeaway:** Semantic chunking eliminated dense-embedding dilution (`97.5% -> 100.0%` dense Recall@5) by isolating facts into focused sentence-level chunks, but cost **4.6x longer CPU ingest** (`733.2s -> 3396.8s`) and **9.0x more vectors** (`1,000 -> 9,040`). Pairing fixed 512-token chunking with lightweight hybrid lexical+dense reranking achieved the same `100.0%` Recall@5 without the ingest or storage overhead.

### Charts

![Recall@5 and Hallucination Rate vs. Document Scale](./results/recall_and_hallucination_vs_scale.png)

![Retrieval and End-to-End Latency vs. Document Scale](./results/latency_vs_scale.png)

All raw CSVs, diagnostic JSONs, and metadata are stored in [`./results`](./results).

## What Broke at Scale & How I Fixed It

Every before/after number below was measured directly on this CPU-only host:

### 1. Dense-Only Recall@5 Dropped 10pp at 5,000 Docs (`100.0% -> 90.0%`)
- **What broke:** Recall@5 fell from `100.0%` (40/40 at 100 docs) to `97.5%` (39/40 at 1k) to `90.0%` (36/40 at 5k). All 4 misses at 5,000 docs (`q_23`, `q_27`, `q_31`, `q_39`) were firmware-protocol queries (`PRJ-1374`, `PRJ-1442`, `PRJ-1510`, `PRJ-1646`). Because every document included boilerplate prose mentioning `"firmware rollouts"`, near-duplicate distractors from the same company pushed the gold documents down to dense ranks **7, 21, 23, and 26**. Notably, the refusal prompt still held **0.0% hallucination** — when the gold doc missed top-5, the model refused cleanly instead of guessing.
- **Fix:** Added two-stage hybrid retrieval in `src/rag/retrieve.py` (`rerank_candidates=50`) that fetches top-50 ACL-filtered candidates from Qdrant and blends cosine similarity with exact lexical overlap (up-weighting alphanumeric IDs like `PRJ-1510`).
- **Before vs. After (5,000 docs, [`results/scale_diagnostics_fixed_5000.json`](./results/scale_diagnostics_fixed_5000.json)):**
  - **Recall@5:** `90.0% (36/40)` -> **`100.0% (40/40)`** (+10.0pp; recovered all 4 missed queries)
  - **Qdrant search + rerank latency:** p50 `2.46 ms -> 5.31 ms`, p95 `2.90 ms -> 6.59 ms` (+3.69 ms overhead, negligible next to ~300 ms CPU query embedding)

### 2. Unindexed ACL Pre-Filters Slowed Qdrant Search 2x at 5,000 Docs
- **What broke:** Enforcing document-level ACLs (`allowed_users` contains `alice` or `bob`) without a Qdrant payload index forced linear payload scanning during vector search.
- **Fix:** Created explicit `KEYWORD` payload indexes on `allowed_users` and `doc_id` in `QdrantStore._create_payload_indexes()`.
- **Before vs. After (5,000 docs, 50 ACL-filtered queries, [`results/scale_diagnostics_fixed_5000.json`](./results/scale_diagnostics_fixed_5000.json)):**
  - **Filtered search latency:** p50 `4.68 ms -> 2.37 ms`, p95 `5.49 ms -> 2.71 ms` (**2.03x faster**)

### 3. Linear CPU Ingestion Growth (`67.5s -> 733.2s -> 3,094.4s`)
- **What broke:** Embedding 100 / 1,000 / 5,000 documents with `nomic-embed-text` on CPU scaled linearly up to **51.6 minutes** at 5,000 docs.
- **Fix:** Batched embedding requests through Ollama's `/api/embed` list endpoint (`batch_size=32`) instead of one document per HTTP request.
- **Before vs. After (1,000 docs ingest-only, [`results/ingest_batching_benchmark.json`](./results/ingest_batching_benchmark.json)):**
  - **`batch_size=1`:** `668.41 s` (`0.668 s/doc`, `1.50 docs/s`)
  - **`batch_size=32`:** `546.59 s` (`0.547 s/doc`, `1.83 docs/s`) — **18.2% faster** (saves ~2 min per 1k docs / ~10 min at 5k docs). Remaining time is pure CPU matrix compute inside `nomic-embed-text`.

### 4. CPU Generation Hit HTTP 180s Timeout (`httpx.ReadTimeout`)
- **What broke:** With top-5 chunks (~1,800 prompt tokens) on CPU-only `qwen2.5:7b-instruct`, generation spiked past the initial `180s` client timeout and crashed mid-run (100-doc E2E p95 reached `173.6s`). Using a different `num_ctx` for judging (512) vs. generation (2048) also triggered Ollama KV-cache reloads (~17.9s per judge call).
- **Fix:** Raised `RAG_HTTP_TIMEOUT_S` default to `600s`, capped decode length with `num_predict=64` + a concise one-sentence prompt, kept `num_ctx=2048` uniform across generation and judging, and added incremental per-question CSV persistence + `--resume` to `evaluate.py`.
- **Before vs. After:** Eliminated all timeout crashes across 150 evaluated questions; E2E p95 stabilized at `65.2s` (1k) and `80.8s` (5k), down from `173.6s` at 100 docs.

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

> **CI note:** The 5 pure ACL unit tests run on every push via GitHub Actions. The live Qdrant + Ollama integration test (`TestAclQdrantIntegration`) is auto-skipped in CI when Qdrant or Ollama are not reachable, and runs automatically when both services are up locally.

```bash
pytest -v tests/test_acl.py
```

### 6. Run the scale evaluation & diagnostic scripts

```bash
# Full scale benchmark (resumable, writes CSVs + PNG charts to results/):
python scripts/evaluate.py --scales 100 1000 5000 --strategies fixed --merge-existing --resume

# Retrieval-only fixed vs. semantic chunking comparison at 1,000 docs:
python scripts/compare_chunking.py --scale 1000

# Before/after payload-index and hybrid-reranking diagnostics at 5,000 docs:
python scripts/scale_diagnostics.py --scale 5000 --strategy fixed --candidate-k 50

# Ingest-only embedding batching benchmark (batch 1 vs 32) at 1,000 docs:
python scripts/benchmark_ingest_batching.py --scale 1000 --limit 1000 --batch-sizes 1 32
```

### 7. Optional: Run the FastAPI service

```bash
PYTHONPATH=src uvicorn rag.api:app --host 0.0.0.0 --port 8000
```

## License

[MIT](./LICENSE)
