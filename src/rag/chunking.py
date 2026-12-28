"""Fixed-size (512-token) and semantic document chunking strategies.

Why compare both strategies in Project 1:
- Fixed 512-token chunking is fast and predictable, but splits mid-thought and
  can separate an entity from its attribute across chunk boundaries.
- Semantic chunking merges consecutive sentences while their embedding cosine
  similarity stays above a threshold (capped at max_tokens), aiming to keep
  cohesive facts together at the cost of extra embedding calls during ingest.

Tokenizer note:
- Uses tiktoken (cl100k_base) as a fast local approximation for Qwen2.5 and
  Nomic token counts. If tiktoken is unavailable or cannot load its BPE file
  offline, falls back cleanly to a deterministic regex word/punctuation
  tokenizer so chunking never crashes or reaches out to the network unexpectedly.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from typing import Protocol

from rag.acl import normalize_allowed_users
from rag.config import ChunkStrategy
from rag.embeddings import cosine_similarity
from rag.models import Chunk, Document

_CHUNK_UUID_NAMESPACE = uuid.UUID("6f8d4e9a-3c2b-4a1d-9e7f-2b5c8a1d4f60")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_FALLBACK_TOKEN_RE = re.compile(r"\S+")


class _Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


_CACHED_ENCODER: _Tokenizer | None = None
_ENCODER_INITIALIZED: bool = False


def _get_tiktoken_encoder() -> _Tokenizer | None:
    """Lazily load tiktoken cl100k_base; return None if unavailable offline."""
    global _CACHED_ENCODER, _ENCODER_INITIALIZED
    if _ENCODER_INITIALIZED:
        return _CACHED_ENCODER
    _ENCODER_INITIALIZED = True
    try:
        import tiktoken  # type: ignore[import-not-found]

        _CACHED_ENCODER = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _CACHED_ENCODER = None
    return _CACHED_ENCODER


def count_tokens(text: str) -> int:
    """Count approximate tokens using tiktoken cl100k_base or regex fallback."""
    if not text.strip():
        return 0
    encoder = _get_tiktoken_encoder()
    if encoder is not None:
        return len(encoder.encode(text))
    return len(_FALLBACK_TOKEN_RE.findall(text))


def deterministic_chunk_id(doc_id: str, strategy: ChunkStrategy, chunk_index: int) -> str:
    """Generate a stable UUIDv5 per (doc_id, strategy, chunk_index).

    Why: makes Qdrant upserts idempotent so re-running ingestion overwrites
    existing chunks instead of creating duplicates.
    """
    key = f"{doc_id}::{strategy}::{chunk_index}"
    return str(uuid.uuid5(_CHUNK_UUID_NAMESPACE, key))


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentences while preserving paragraph boundaries."""
    sentences: list[str] = []
    for paragraph in re.split(r"\n{2,}", text.strip()):
        cleaned = " ".join(paragraph.split())
        if not cleaned:
            continue
        parts = _SENTENCE_SPLIT_RE.split(cleaned)
        for part in parts:
            s = part.strip()
            if s:
                sentences.append(s)
    return sentences


def _split_text_fixed(text: str, max_tokens: int, overlap_tokens: int) -> list[tuple[str, int]]:
    """Split raw text into overlapping windows of at most max_tokens."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens")

    encoder = _get_tiktoken_encoder()
    step = max_tokens - overlap_tokens
    windows: list[tuple[str, int]] = []

    if encoder is not None:
        token_ids = encoder.encode(text)
        if not token_ids:
            return []
        for start in range(0, len(token_ids), step):
            slice_ids = token_ids[start : start + max_tokens]
            chunk_text = encoder.decode(slice_ids).strip()
            if chunk_text:
                windows.append((chunk_text, len(slice_ids)))
            if start + max_tokens >= len(token_ids):
                break
        return windows

    words = _FALLBACK_TOKEN_RE.findall(text)
    if not words:
        return []
    for start in range(0, len(words), step):
        slice_words = words[start : start + max_tokens]
        chunk_text = " ".join(slice_words).strip()
        if chunk_text:
            windows.append((chunk_text, len(slice_words)))
        if start + max_tokens >= len(words):
            break
    return windows


def chunk_fixed(
    doc: Document,
    max_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[Chunk]:
    """Split a document into fixed-size token windows with overlap."""
    allowed = normalize_allowed_users(doc.owner_id, doc.allowed_users)
    windows = _split_text_fixed(doc.text, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    return [
        Chunk(
            chunk_id=deterministic_chunk_id(doc.doc_id, "fixed", idx),
            doc_id=doc.doc_id,
            chunk_index=idx,
            text=chunk_text,
            owner_id=doc.owner_id.strip().lower(),
            allowed_users=allowed,
            source=doc.source,
            strategy="fixed",
            token_count=tok_count,
        )
        for idx, (chunk_text, tok_count) in enumerate(windows)
    ]


def chunk_semantic(
    doc: Document,
    embed_fn: Callable[[list[str]], list[list[float]]],
    similarity_threshold: float = 0.75,
    max_tokens: int = 512,
) -> list[Chunk]:
    """Merge consecutive sentences while adjacent cosine similarity >= threshold.

    Capped at max_tokens so semantically homogeneous documents never produce
    oversized chunks that exceed the embedding model's context window.
    """
    allowed = normalize_allowed_users(doc.owner_id, doc.allowed_users)
    sentences = split_sentences(doc.text)
    if not sentences:
        return []

    if len(sentences) == 1:
        raw_texts = [t for t, _ in _split_text_fixed(sentences[0], max_tokens, overlap_tokens=0)]
    else:
        embeddings = embed_fn(sentences)
        groups: list[list[str]] = [[sentences[0]]]
        current_tokens = count_tokens(sentences[0])

        for idx in range(1, len(sentences)):
            sent = sentences[idx]
            sent_tokens = count_tokens(sent)
            sim = cosine_similarity(embeddings[idx - 1], embeddings[idx])

            if sim >= similarity_threshold and (current_tokens + sent_tokens) <= max_tokens:
                groups[-1].append(sent)
                current_tokens += sent_tokens
            else:
                groups.append([sent])
                current_tokens = sent_tokens

        raw_texts = []
        for group in groups:
            merged = " ".join(group).strip()
            if count_tokens(merged) <= max_tokens:
                raw_texts.append(merged)
            else:
                raw_texts.extend(
                    t for t, _ in _split_text_fixed(merged, max_tokens, overlap_tokens=0)
                )

    return [
        Chunk(
            chunk_id=deterministic_chunk_id(doc.doc_id, "semantic", idx),
            doc_id=doc.doc_id,
            chunk_index=idx,
            text=chunk_text,
            owner_id=doc.owner_id.strip().lower(),
            allowed_users=allowed,
            source=doc.source,
            strategy="semantic",
            token_count=count_tokens(chunk_text),
        )
        for idx, chunk_text in enumerate(raw_texts)
    ]


def chunk_document(
    doc: Document,
    strategy: ChunkStrategy,
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    fixed_max_tokens: int = 512,
    fixed_overlap: int = 64,
    semantic_threshold: float = 0.75,
    semantic_max_tokens: int = 512,
) -> list[Chunk]:
    """Dispatch chunking to either fixed or semantic strategy."""
    if strategy == "fixed":
        return chunk_fixed(doc, max_tokens=fixed_max_tokens, overlap_tokens=fixed_overlap)
    if strategy == "semantic":
        if embed_fn is None:
            raise ValueError("embed_fn is required when strategy='semantic'.")
        return chunk_semantic(
            doc,
            embed_fn=embed_fn,
            similarity_threshold=semantic_threshold,
            max_tokens=semantic_max_tokens,
        )
    raise ValueError(f"Unknown chunking strategy: {strategy!r}")
