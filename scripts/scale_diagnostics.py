#!/usr/bin/env python3
"""Measure real before/after fixes for scale bottlenecks on indexed Qdrant collections.

1. Payload index impact: compares ACL pre-filtered Qdrant search latency (p50/p95)
   on the same vectors WITH vs. WITHOUT a KEYWORD payload index on allowed_users.
2. Hybrid reranking impact: compares pure dense top-5 Recall@5 vs. two-stage
   over-fetch (top-20) + lexical-overlap reranking on the 40 answerable questions.

Writes real numbers to results/scale_diagnostics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag.acl import ACL_PAYLOAD_FIELD, to_qdrant_filter
from rag.config import get_settings
from rag.embeddings import OllamaEmbedder
from rag.models import RetrievedChunk
from rag.retrieve import rerank_hybrid
from rag.store import QdrantStore


def percentile(vals: list[float], p: float) -> float:
    return float(np.percentile(np.array(vals, dtype=np.float64), p)) if vals else 0.0


def benchmark_payload_index(
    client: QdrantClient,
    source_collection: str,
    query_vectors: list[list[float]],
) -> dict[str, Any]:
    """Clone points from source_collection into a temp collection without indexes,
    measure ACL-filtered Qdrant search latency before and after creating the
    KEYWORD payload index on allowed_users.
    """
    temp_name = f"diag_noindex_{uuid.uuid4().hex[:8]}"
    info = client.get_collection(source_collection)
    vec_size = int(info.config.params.vectors.size)  # type: ignore[union-attr]

    client.create_collection(
        collection_name=temp_name,
        vectors_config=models.VectorParams(size=vec_size, distance=models.Distance.COSINE),
    )

    try:
        # Scroll all points (with vectors + payloads) from source and copy into temp_name
        offset: Any = None
        copied = 0
        while True:
            records, offset = client.scroll(
                collection_name=source_collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if not records:
                break
            points = [
                models.PointStruct(id=r.id, vector=r.vector, payload=r.payload)  # type: ignore[arg-type]
                for r in records
            ]
            client.upsert(collection_name=temp_name, points=points, wait=True)
            copied += len(points)
            if offset is None:
                break

        def _time_filtered_queries() -> dict[str, float]:
            lat_ms: list[float] = []
            # Warmup 3 queries
            for qv in query_vectors[:3]:
                client.query_points(
                    collection_name=temp_name,
                    query=qv,
                    query_filter=to_qdrant_filter("alice"),
                    limit=5,
                    with_payload=False,
                )
            for idx, qv in enumerate(query_vectors):
                user = "alice" if idx % 2 == 0 else "bob"
                t0 = time.perf_counter()
                client.query_points(
                    collection_name=temp_name,
                    query=qv,
                    query_filter=to_qdrant_filter(user),
                    limit=5,
                    with_payload=True,
                )
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
            return {
                "p50_ms": round(percentile(lat_ms, 50), 2),
                "p95_ms": round(percentile(lat_ms, 95), 2),
                "mean_ms": round(float(np.mean(lat_ms)), 2),
            }

        before = _time_filtered_queries()
        client.create_payload_index(
            collection_name=temp_name,
            field_name=ACL_PAYLOAD_FIELD,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
        after = _time_filtered_queries()
        return {
            "source_collection": source_collection,
            "points_cloned": copied,
            "num_queries": len(query_vectors),
            "without_payload_index": before,
            "with_payload_index": after,
        }
    finally:
        if client.collection_exists(temp_name):
            client.delete_collection(temp_name)


def benchmark_hybrid_rerank(
    store: QdrantStore,
    qa_answerable: list[dict[str, Any]],
    query_vectors: list[list[float]],
    candidate_k: int = 20,
) -> dict[str, Any]:
    """Compare pure dense top-5 Recall@5 vs. top-20 dense + lexical hybrid rerank."""
    dense_hits = 0
    hybrid_hits = 0
    dense_ms: list[float] = []
    hybrid_ms: list[float] = []
    missed_before: list[str] = []
    recovered: list[str] = []

    for qa, qv in zip(qa_answerable, query_vectors, strict=True):
        gold = str(qa["gold_doc_id"])
        user = qa.get("eval_user", "admin")

        t0 = time.perf_counter()
        top5 = store.search(query_vector=qv, user_id=user, top_k=5)
        dense_ms.append((time.perf_counter() - t0) * 1000.0)
        hit_dense = gold in [c.doc_id for c in top5]
        if hit_dense:
            dense_hits += 1
        else:
            missed_before.append(qa["question_id"])

        t1 = time.perf_counter()
        cands: list[RetrievedChunk] = store.search(query_vector=qv, user_id=user, top_k=candidate_k)
        reranked = rerank_hybrid(query=qa["question"], candidates=cands, top_k=5)
        hybrid_ms.append((time.perf_counter() - t1) * 1000.0)
        hit_hybrid = gold in [c.doc_id for c in reranked]
        if hit_hybrid:
            hybrid_hits += 1
            if not hit_dense:
                recovered.append(qa["question_id"])

    n = len(qa_answerable)
    return {
        "collection": store.collection_name,
        "num_answerable": n,
        "candidate_k": candidate_k,
        "dense_top5": {
            "recall_at_5": round(dense_hits / n, 4) if n else 0.0,
            "hits": dense_hits,
            "search_p50_ms": round(percentile(dense_ms, 50), 2),
            "search_p95_ms": round(percentile(dense_ms, 95), 2),
        },
        "hybrid_rerank_top5": {
            "recall_at_5": round(hybrid_hits / n, 4) if n else 0.0,
            "hits": hybrid_hits,
            "search_p50_ms": round(percentile(hybrid_ms, 50), 2),
            "search_p95_ms": round(percentile(hybrid_ms, 95), 2),
        },
        "missed_by_dense": missed_before,
        "recovered_by_hybrid": recovered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real before/after scale diagnostics.")
    parser.add_argument("--scale", type=int, default=5000, help="Scale collection to diagnose.")
    parser.add_argument("--strategy", default="fixed", choices=["fixed", "semantic"])
    parser.add_argument("--candidate-k", type=int, default=20)
    args = parser.parse_args()

    settings = get_settings()
    collection = f"rag_eval_{args.strategy}_{args.scale}"
    qa_path = PROJECT_ROOT / "data" / "qa_pairs.jsonl"
    qa_all = [json.loads(line) for line in qa_path.read_text(encoding="utf-8").splitlines()]
    qa_ans = [q for q in qa_all if q["answerable"]]

    with OllamaEmbedder(settings.ollama_host, settings.embed_model, timeout_s=settings.http_timeout_s) as emb:
        all_vecs = emb.embed_texts([q["question"] for q in qa_all])
        ans_vecs = [v for q, v in zip(qa_all, all_vecs, strict=True) if q["answerable"]]

    store = QdrantStore(url=settings.qdrant_url, collection_name=collection)
    payload_res = benchmark_payload_index(store.client, collection, all_vecs)
    hybrid_res = benchmark_hybrid_rerank(store, qa_ans, ans_vecs, candidate_k=args.candidate_k)

    out = {
        "scale": args.scale,
        "strategy": args.strategy,
        "payload_index_benchmark": payload_res,
        "hybrid_rerank_benchmark": hybrid_res,
    }
    out_path = PROJECT_ROOT / "results" / f"scale_diagnostics_{args.strategy}_{args.scale}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
