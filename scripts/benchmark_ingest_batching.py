#!/usr/bin/env python3
"""Ingest-only benchmark comparing Ollama /api/embed batch sizes (1 vs 32 vs 64).

Measures real wall-clock embedding throughput on CPU for the same corpus
without running LLM Q&A, writing results to results/ingest_batching_benchmark.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag.config import get_settings
from rag.embeddings import OllamaEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ollama embedding batch sizes.")
    parser.add_argument("--scale", type=int, default=1000, help="Corpus file docs_<scale>.jsonl")
    parser.add_argument("--limit", type=int, default=1000, help="Number of docs to embed per batch size")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 64])
    args = parser.parse_args()

    settings = get_settings()
    corpus_path = PROJECT_ROOT / "data" / f"docs_{args.scale}.jsonl"
    texts = [
        json.loads(line)["text"]
        for line in corpus_path.read_text(encoding="utf-8").splitlines()[: args.limit]
    ]

    results: list[dict[str, Any]] = []
    for bs in args.batch_sizes:
        with OllamaEmbedder(
            ollama_host=settings.ollama_host,
            model=settings.embed_model,
            batch_size=bs,
            timeout_s=settings.http_timeout_s,
        ) as emb:
            t0 = time.perf_counter()
            vecs = emb.embed_texts(texts)
            dt = time.perf_counter() - t0
        row = {
            "batch_size": bs,
            "num_texts": len(vecs),
            "total_seconds": round(dt, 2),
            "seconds_per_doc": round(dt / len(vecs), 4) if vecs else 0.0,
            "docs_per_second": round(len(vecs) / dt, 2) if dt > 0 else 0.0,
        }
        results.append(row)
        print(f"batch_size={bs:2d}: {len(vecs)} docs in {dt:.2f}s ({row['seconds_per_doc']:.3f}s/doc, {row['docs_per_second']:.2f} docs/s)", flush=True)

    out_path = PROJECT_ROOT / "results" / "ingest_batching_benchmark.json"
    out_path.write_text(
        json.dumps({"scale": args.scale, "limit": args.limit, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
