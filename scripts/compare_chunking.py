#!/usr/bin/env python3
"""Compare fixed (512-token) vs. semantic chunking at a given scale (retrieval-only).

Measures chunk count, ingest time, Recall@5 (pure dense and hybrid rerank k=50),
and retrieval latency p50/p95 on all 40 answerable questions. Reuses an existing
fixed collection if present (reading its recorded ingest metadata), and ingests
semantic chunks fresh into rag_eval_semantic_<scale>.

Saves results to results/chunking_comparison_<scale>.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag.config import ChunkStrategy, get_settings
from rag.embeddings import OllamaEmbedder
from rag.ingest.pdf import ingest_documents
from rag.models import Document
from rag.retrieve import Retriever
from rag.store import QdrantStore


@dataclass
class ChunkingCompareRow:
    scale: int
    strategy: str
    num_chunks: int
    avg_chunks_per_doc: float
    ingest_time_s: float
    dense_recall_at_5: float
    hybrid_k50_recall_at_5: float
    retrieval_p50_ms: float
    retrieval_p95_ms: float


def load_docs(path: Path) -> list[Document]:
    docs: list[Document] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        docs.append(Document(r["doc_id"], r["text"], r["owner_id"], list(r["allowed_users"]), r.get("source", ""), r.get("title", "")))
    return docs


def eval_strategy(
    scale: int,
    strategy: ChunkStrategy,
    docs: list[Document],
    qa_ans: list[dict[str, Any]],
    embedder: OllamaEmbedder,
    results_dir: Path,
) -> ChunkingCompareRow:
    settings = get_settings()
    collection = f"rag_eval_{strategy}_{scale}"
    meta_path = results_dir / f"ingest_{strategy}_{scale}.json"
    store = QdrantStore(settings.qdrant_url, collection, settings.upsert_batch_size)

    if store.client.collection_exists(collection) and store.count_points() >= len(docs) and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        num_chunks = int(meta["num_chunks"])
        ingest_s = float(meta["ingest_time_s"])
        print(f"Reusing {collection}: {num_chunks} chunks (ingest={ingest_s:.2f}s)", flush=True)
    else:
        print(f"Ingesting {len(docs)} docs with strategy={strategy}...", flush=True)
        t0 = time.perf_counter()
        num_chunks = ingest_documents(
            docs,
            embedder=embedder,
            store=store,
            settings=settings,
            strategy=strategy,
            recreate_collection=True,
        )
        ingest_s = time.perf_counter() - t0
        meta_path.write_text(
            json.dumps({"scale": scale, "strategy": strategy, "num_chunks": num_chunks, "ingest_time_s": round(ingest_s, 2)}),
            encoding="utf-8",
        )
        print(f"Ingested {len(docs)} docs -> {num_chunks} chunks in {ingest_s:.2f}s", flush=True)

    dense_ret = Retriever(embedder, store, default_top_k=5)
    hybrid_ret = Retriever(embedder, store, default_top_k=5, rerank_candidates=50)

    dense_hits = 0
    hybrid_hits = 0
    lats: list[float] = []
    for qa in qa_ans:
        gold = str(qa["gold_doc_id"])
        user = qa.get("eval_user", "admin")
        r_dense = dense_ret.retrieve(qa["question"], user, top_k=5)
        lats.append(r_dense.latency_ms)
        if gold in {c.doc_id for c in r_dense.chunks}:
            dense_hits += 1

        r_hyb = hybrid_ret.retrieve(qa["question"], user, top_k=5)
        if gold in {c.doc_id for c in r_hyb.chunks}:
            hybrid_hits += 1

    n = len(qa_ans)
    row = ChunkingCompareRow(
        scale=scale,
        strategy=strategy,
        num_chunks=num_chunks,
        avg_chunks_per_doc=round(num_chunks / len(docs), 2),
        ingest_time_s=round(ingest_s, 2),
        dense_recall_at_5=round(dense_hits / n, 4),
        hybrid_k50_recall_at_5=round(hybrid_hits / n, 4),
        retrieval_p50_ms=round(float(np.percentile(lats, 50)), 2),
        retrieval_p95_ms=round(float(np.percentile(lats, 95)), 2),
    )
    print(f"Result {strategy}@{scale}: {row}", flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval-only fixed vs semantic chunking comparison.")
    parser.add_argument("--scale", type=int, default=1000)
    args = parser.parse_args()

    settings = get_settings()
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    docs = load_docs(PROJECT_ROOT / "data" / f"docs_{args.scale}.jsonl")
    qa_ans = [
        json.loads(line)
        for line in (PROJECT_ROOT / "data" / "qa_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["answerable"]
    ]

    rows: list[ChunkingCompareRow] = []
    with OllamaEmbedder(settings.ollama_host, settings.embed_model, settings.embed_batch_size, settings.http_timeout_s) as emb:
        for strat in ("fixed", "semantic"):
            rows.append(eval_strategy(args.scale, strat, docs, qa_ans, emb, results_dir))  # type: ignore[arg-type]

    out_csv = results_dir / f"chunking_comparison_{args.scale}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))
    print(f"Saved {out_csv}", flush=True)


if __name__ == "__main__":
    main()
