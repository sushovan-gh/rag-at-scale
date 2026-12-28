"""PDF text extraction and document ingestion pipeline.

Why pypdf:
- Pure Python, minimal dependency footprint, zero native build tools required,
  and deterministic page-by-page extraction for text-based PDFs.
"""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from rag.acl import normalize_allowed_users
from rag.chunking import chunk_document
from rag.config import ChunkStrategy, Settings
from rag.embeddings import OllamaEmbedder
from rag.models import Chunk, Document
from rag.store import QdrantStore


def extract_pdf_text(source: Path | bytes) -> str:
    """Extract text from a PDF file path or raw bytes, separated by blank lines."""
    reader = PdfReader(BytesIO(source) if isinstance(source, bytes) else str(source))
    pages: list[str] = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def load_pdf_document(
    source: Path | bytes,
    *,
    doc_id: str,
    owner_id: str,
    allowed_users: list[str],
    source_name: str = "",
) -> Document:
    """Parse a PDF into a Document with validated ACL metadata."""
    text = extract_pdf_text(source)
    if not text:
        raise ValueError(f"No extractable text found in PDF for doc_id={doc_id!r}.")
    resolved_source = source_name or (str(source) if isinstance(source, Path) else doc_id)
    return Document(
        doc_id=doc_id,
        text=text,
        owner_id=owner_id.strip().lower(),
        allowed_users=normalize_allowed_users(owner_id, allowed_users),
        source=resolved_source,
        title=resolved_source,
    )


def ingest_documents(
    documents: Sequence[Document],
    *,
    embedder: OllamaEmbedder,
    store: QdrantStore,
    settings: Settings,
    strategy: ChunkStrategy | None = None,
    recreate_collection: bool = False,
) -> int:
    """Chunk, embed, and upsert a sequence of Documents into Qdrant.

    Returns total chunks indexed.
    """
    active_strategy: ChunkStrategy = strategy or settings.chunk_strategy
    all_chunks: list[Chunk] = []

    for doc in documents:
        doc_chunks = chunk_document(
            doc,
            strategy=active_strategy,
            embed_fn=embedder.embed_texts if active_strategy == "semantic" else None,
            fixed_max_tokens=settings.fixed_chunk_tokens,
            fixed_overlap=settings.fixed_chunk_overlap,
            semantic_threshold=settings.semantic_sim_threshold,
            semantic_max_tokens=settings.semantic_max_tokens,
        )
        all_chunks.extend(doc_chunks)

    if not all_chunks:
        return 0

    vectors = embedder.embed_texts([c.text for c in all_chunks])
    store.ensure_collection(vector_size=len(vectors[0]), recreate=recreate_collection)
    return store.upsert_chunks(all_chunks, vectors)


def ingest_pdf(
    source: Path | bytes,
    *,
    doc_id: str,
    owner_id: str,
    allowed_users: list[str],
    embedder: OllamaEmbedder,
    store: QdrantStore,
    settings: Settings,
    strategy: ChunkStrategy | None = None,
    source_name: str = "",
) -> int:
    """Convenience wrapper to parse and ingest a single PDF."""
    doc = load_pdf_document(
        source,
        doc_id=doc_id,
        owner_id=owner_id,
        allowed_users=allowed_users,
        source_name=source_name,
    )
    return ingest_documents(
        [doc],
        embedder=embedder,
        store=store,
        settings=settings,
        strategy=strategy,
    )
