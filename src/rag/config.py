"""Environment-driven configuration for the RAG pipeline.

Why a frozen dataclass instead of a heavy config framework:
- Keeps dependencies minimal and avoids hidden side effects during tests.
- All endpoints default to local Docker/Ollama ports so the project runs with
  zero API keys and zero cloud fallbacks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, cast

ChunkStrategy = Literal["fixed", "semantic"]


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    ollama_host: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    llm_model: str = "qwen2.5:7b-instruct"
    embed_model: str = "nomic-embed-text"
    collection_name: str = "rag_documents"
    chunk_strategy: ChunkStrategy = "fixed"
    fixed_chunk_tokens: int = 512
    fixed_chunk_overlap: int = 64
    semantic_sim_threshold: float = 0.75
    semantic_max_tokens: int = 512
    top_k: int = 5
    embed_batch_size: int = 32
    upsert_batch_size: int = 64
    http_timeout_s: float = 180.0


def get_settings() -> Settings:
    """Build Settings from environment variables with safe local defaults."""
    raw_strategy = os.getenv("RAG_CHUNK_STRATEGY", "fixed").strip().lower()
    if raw_strategy not in ("fixed", "semantic"):
        raise ValueError(
            f"Unsupported RAG_CHUNK_STRATEGY={raw_strategy!r}; expected 'fixed' or 'semantic'."
        )
    strategy = cast(ChunkStrategy, raw_strategy)
    return Settings(
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/"),
        llm_model=os.getenv("RAG_LLM_MODEL", "qwen2.5:7b-instruct"),
        embed_model=os.getenv("RAG_EMBED_MODEL", "nomic-embed-text"),
        collection_name=os.getenv("RAG_COLLECTION_NAME", "rag_documents"),
        chunk_strategy=strategy,
        fixed_chunk_tokens=int(os.getenv("RAG_FIXED_CHUNK_TOKENS", "512")),
        fixed_chunk_overlap=int(os.getenv("RAG_FIXED_CHUNK_OVERLAP", "64")),
        semantic_sim_threshold=float(os.getenv("RAG_SEMANTIC_SIM_THRESHOLD", "0.75")),
        semantic_max_tokens=int(os.getenv("RAG_SEMANTIC_MAX_TOKENS", "512")),
        top_k=int(os.getenv("RAG_TOP_K", "5")),
        embed_batch_size=int(os.getenv("RAG_EMBED_BATCH_SIZE", "32")),
        upsert_batch_size=int(os.getenv("RAG_UPSERT_BATCH_SIZE", "64")),
        http_timeout_s=float(os.getenv("RAG_HTTP_TIMEOUT_S", "180.0")),
    )
