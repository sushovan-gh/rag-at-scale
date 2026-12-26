"""ACL-enforced retrieval layer with per-query latency instrumentation.

Supports pure dense vector search (default) and optional two-stage hybrid
reranking (fetch top-N authorized candidates from Qdrant, then combine dense
cosine score with exact token-overlap score to recover alphanumeric codes like
PRJ-1000 that get diluted in dense embeddings at 1k-5k+ document scale).
"""

from __future__ import annotations

import re
import time

from rag.acl import validate_user
from rag.embeddings import OllamaEmbedder
from rag.models import RetrievalResult, RetrievedChunk
from rag.store import QdrantStore

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOPWORDS: frozenset[str] = frozenset({
    "what", "was", "were", "the", "for", "and", "that", "this", "with", "from",
    "which", "must", "who", "how", "many", "did", "are", "does", "all", "have",
})


def _lexical_overlap_score(query: str, text: str) -> float:
    """Compute query-term recall in chunk text, giving extra weight to codes/digits."""
    q_tokens = [t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 2 and t not in _STOPWORDS]
    if not q_tokens:
        return 0.0
    doc_tokens = set(_TOKEN_RE.findall(text.lower()))
    total_w = 0.0
    matched_w = 0.0
    for tok in q_tokens:
        # Alphanumeric identifiers (e.g. prj-1000, cobalt-2) carry stronger specificity.
        weight = 3.0 if any(ch.isdigit() for ch in tok) else 1.0
        total_w += weight
        if tok in doc_tokens:
            matched_w += weight
    return matched_w / total_w if total_w > 0.0 else 0.0


def rerank_hybrid(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int,
    lexical_weight: float = 0.35,
) -> list[RetrievedChunk]:
    """Blend dense cosine similarity with exact lexical overlap over ACL-filtered candidates."""
    scored: list[tuple[float, RetrievedChunk]] = []
    for chunk in candidates:
        lex = _lexical_overlap_score(query, chunk.text)
        blended = (1.0 - lexical_weight) * chunk.score + lexical_weight * lex
        scored.append((blended, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]


class Retriever:
    """Embeds a user query and retrieves top-k authorized chunks from Qdrant."""

    def __init__(
        self,
        embedder: OllamaEmbedder,
        store: QdrantStore,
        default_top_k: int = 5,
        rerank_candidates: int = 0,
        lexical_weight: float = 0.35,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.default_top_k = default_top_k
        self.rerank_candidates = rerank_candidates
        self.lexical_weight = lexical_weight

    def retrieve(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Retrieve top-k chunks visible to user_id and measure latency in ms."""
        validated_user = validate_user(user_id)
        k = top_k if top_k is not None else self.default_top_k
        fetch_k = max(k, self.rerank_candidates) if self.rerank_candidates > k else k

        t0 = time.perf_counter()
        query_vector = self.embedder.embed_query(query)
        chunks = self.store.search(
            query_vector=query_vector,
            user_id=validated_user,
            top_k=fetch_k,
        )
        if self.rerank_candidates > k and len(chunks) > 1:
            chunks = rerank_hybrid(
                query=query,
                candidates=chunks,
                top_k=k,
                lexical_weight=self.lexical_weight,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return RetrievalResult(
            query=query,
            user_id=validated_user,
            chunks=chunks,
            latency_ms=latency_ms,
        )
