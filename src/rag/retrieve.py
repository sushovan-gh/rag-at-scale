"""ACL-enforced retrieval layer with per-query latency instrumentation."""

from __future__ import annotations

import time

from rag.acl import validate_user
from rag.embeddings import OllamaEmbedder
from rag.models import RetrievalResult
from rag.store import QdrantStore


class Retriever:
    """Embeds a user query and retrieves top-k authorized chunks from Qdrant."""

    def __init__(
        self,
        embedder: OllamaEmbedder,
        store: QdrantStore,
        default_top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Retrieve top-k chunks visible to `user_id` and measure latency in ms."""
        validated_user = validate_user(user_id)
        k = top_k if top_k is not None else self.default_top_k

        t0 = time.perf_counter()
        query_vector = self.embedder.embed_query(query)
        chunks = self.store.search(
            query_vector=query_vector,
            user_id=validated_user,
            top_k=k,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return RetrievalResult(
            query=query,
            user_id=validated_user,
            chunks=chunks,
            latency_ms=latency_ms,
        )
