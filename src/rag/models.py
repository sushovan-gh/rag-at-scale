"""Core data structures shared across ingestion, storage, retrieval, and eval.

Why explicit dataclasses:
- Separates transport/API concerns (FastAPI/Pydantic) from pipeline logic so
  core modules and unit tests stay lightweight and strictly typed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag.config import ChunkStrategy


@dataclass(frozen=True)
class Document:
    """A source document with ownership and document-level ACL metadata."""

    doc_id: str
    text: str
    owner_id: str
    allowed_users: list[str]
    source: str = ""
    title: str = ""


@dataclass(frozen=True)
class Chunk:
    """A single chunk derived from a Document, carrying its parent ACL metadata.

    Why duplicate owner_id and allowed_users onto every chunk:
    Qdrant pre-filters operate on point payloads during HNSW traversal. Storing
    ACL metadata directly on each chunk avoids cross-collection joins at query
    time and guarantees unauthorized chunks are never scored or returned.
    """

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    owner_id: str
    allowed_users: list[str]
    source: str
    strategy: ChunkStrategy
    token_count: int


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by Qdrant with its similarity score."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    score: float
    owner_id: str
    allowed_users: list[str]
    source: str


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked retrieval output and timing for a single user query."""

    query: str
    user_id: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass(frozen=True)
class GenerationResult:
    """End-to-end RAG answer, refusal flag, citations, and latency breakdown."""

    query: str
    user_id: str
    answer: str
    refused: bool
    sources: list[str]
    retrieved_doc_ids: list[str]
    retrieval_latency_ms: float
    generation_latency_ms: float
    e2e_latency_ms: float
