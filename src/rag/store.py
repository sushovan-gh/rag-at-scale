"""Qdrant vector store wrapper with payload indexes and ACL pre-filtering.

Why keyword payload indexes on `allowed_users` and `doc_id`:
- Without an index on `allowed_users`, Qdrant must scan payloads linearly when
  filtering, which degrades retrieval p95 latency at 1,000–5,000+ documents.
- Passing `query_filter=to_qdrant_filter(user_id)` inside `query_points` ensures
  ACL enforcement happens inside the vector index before top-k scoring.
"""

from __future__ import annotations

from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from rag.acl import ACL_PAYLOAD_FIELD, to_qdrant_filter
from rag.models import Chunk, RetrievedChunk


class QdrantStore:
    """Manages a Qdrant collection for ACL-protected RAG chunks."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "rag_documents",
        upsert_batch_size: int = 64,
        timeout_s: float = 60.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection_name = collection_name
        self.upsert_batch_size = max(1, upsert_batch_size)
        self.client = QdrantClient(url=self.url, timeout=timeout_s)

    def ensure_collection(self, vector_size: int, recreate: bool = False) -> None:
        """Create (or recreate) the collection and its keyword payload indexes."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            self._create_payload_indexes()

    def _create_payload_indexes(self) -> None:
        """Index `allowed_users` and `doc_id` as KEYWORD fields for fast pre-filtering."""
        for field_name in (ACL_PAYLOAD_FIELD, "doc_id"):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def delete_collection(self) -> None:
        """Delete the collection if it exists (used by tests and fresh eval runs)."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        """Upsert chunks and their embeddings in batches.

        Returns the number of points upserted.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunks/vectors length mismatch: {len(chunks)} vs {len(vectors)}"
            )
        if not chunks:
            return 0

        total = 0
        for start in range(0, len(chunks), self.upsert_batch_size):
            batch_chunks = chunks[start : start + self.upsert_batch_size]
            batch_vecs = vectors[start : start + self.upsert_batch_size]
            points = [
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector=list(vec),
                    payload={
                        "doc_id": chunk.doc_id,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "owner_id": chunk.owner_id,
                        ACL_PAYLOAD_FIELD: chunk.allowed_users,
                        "source": chunk.source,
                        "strategy": chunk.strategy,
                        "token_count": chunk.token_count,
                    },
                )
                for chunk, vec in zip(batch_chunks, batch_vecs, strict=True)
            ]
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            total += len(points)
        return total

    def search(
        self,
        query_vector: Sequence[float],
        user_id: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Run an ACL pre-filtered vector search for `user_id`.

        The Qdrant filter is constructed by `to_qdrant_filter(user_id)` and
        applied inside Qdrant before similarity ranking.
        """
        qdrant_filter = to_qdrant_filter(user_id)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    doc_id=str(payload.get("doc_id", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                    owner_id=str(payload.get("owner_id", "")),
                    allowed_users=list(payload.get(ACL_PAYLOAD_FIELD, [])),
                    source=str(payload.get("source", "")),
                )
            )
        return results

    def count_points(self) -> int:
        """Return total number of indexed chunks in the collection."""
        info = self.client.count(collection_name=self.collection_name, exact=True)
        return int(info.count)
