"""Local embedding client backed by Ollama's `/api/embed` HTTP endpoint.

Why call Ollama directly over HTTP with `httpx`:
- Avoids heavy wrapper frameworks that hide batching and timeouts.
- `/api/embed` accepts a list of strings in one request, which cuts HTTP
  overhead significantly when indexing 1,000–5,000 documents on CPU.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import httpx


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors.

    Returns 0.0 if either vector has zero norm so callers never hit NaN/ZeroDivision.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch: {len(vec_a)} vs {len(vec_b)}"
        )
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class OllamaEmbedder:
    """Batched embedding client for local Ollama models (default: nomic-embed-text)."""

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        batch_size: int = 32,
        timeout_s: float = 180.0,
    ) -> None:
        self.ollama_host = ollama_host.rstrip("/")
        self.model = model
        self.batch_size = max(1, batch_size)
        self._client = httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> OllamaEmbedder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts in batches, preserving input order."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        url = f"{self.ollama_host}/api/embed"
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = self._client.post(
                url,
                json={"model": self.model, "input": batch},
            )
            response.raise_for_status()
            payload = response.json()
            batch_embeddings = payload.get("embeddings")
            if not isinstance(batch_embeddings, list) or len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    f"Unexpected Ollama /api/embed response: expected {len(batch)} vectors."
                )
            vectors.extend(batch_embeddings)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([query])[0]
