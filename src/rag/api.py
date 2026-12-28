"""FastAPI HTTP interface for the local ACL-protected RAG pipeline.

Why require `user_id` on every query and ingest request:
- Makes document-level ACL explicit at the API boundary instead of relying on
  implicit defaults that could accidentally expose private documents.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.acl import validate_user
from rag.config import ChunkStrategy, Settings, get_settings
from rag.embeddings import OllamaEmbedder
from rag.generate import OllamaGenerator
from rag.ingest.pdf import ingest_documents, ingest_pdf
from rag.models import Document
from rag.retrieve import Retriever
from rag.store import QdrantStore


class TextIngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    owner_id: str = Field(..., description="One of: alice, bob, admin")
    allowed_users: list[str] = Field(default_factory=list)
    source: str = ""
    strategy: ChunkStrategy | None = None


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    user_id: str = Field(..., description="One of: alice, bob, admin")
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    retrieval_latency_ms: float
    generation_latency_ms: float
    e2e_latency_ms: float


class _AppState:
    settings: Settings
    embedder: OllamaEmbedder
    store: QdrantStore
    retriever: Retriever
    generator: OllamaGenerator


state = _AppState()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    state.settings = settings
    state.embedder = OllamaEmbedder(
        ollama_host=settings.ollama_host,
        model=settings.embed_model,
        batch_size=settings.embed_batch_size,
        timeout_s=settings.http_timeout_s,
    )
    state.store = QdrantStore(
        url=settings.qdrant_url,
        collection_name=settings.collection_name,
        upsert_batch_size=settings.upsert_batch_size,
    )
    state.retriever = Retriever(
        embedder=state.embedder,
        store=state.store,
        default_top_k=settings.top_k,
    )
    state.generator = OllamaGenerator(
        ollama_host=settings.ollama_host,
        model=settings.llm_model,
        timeout_s=settings.http_timeout_s,
    )
    try:
        yield
    finally:
        state.embedder.close()
        state.generator.close()


app = FastAPI(
    title="01-rag-at-scale",
    description="Local RAG service with Qdrant pre-filtered document-level ACLs.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check exposing configured local model and store endpoints."""
    return {
        "status": "ok",
        "ollama_host": state.settings.ollama_host,
        "qdrant_url": state.settings.qdrant_url,
        "llm_model": state.settings.llm_model,
        "embed_model": state.settings.embed_model,
    }


@app.post("/ingest/text", response_model=IngestResponse)
def ingest_text_endpoint(req: TextIngestRequest) -> IngestResponse:
    """Ingest a plain-text document with document-level ACL metadata."""
    try:
        owner = validate_user(req.owner_id)
        allowed = [validate_user(u) for u in req.allowed_users]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    doc = Document(
        doc_id=req.doc_id,
        text=req.text,
        owner_id=owner,
        allowed_users=allowed,
        source=req.source or req.doc_id,
    )
    chunks_indexed = ingest_documents(
        [doc],
        embedder=state.embedder,
        store=state.store,
        settings=state.settings,
        strategy=req.strategy,
    )
    return IngestResponse(doc_id=req.doc_id, chunks_indexed=chunks_indexed)


@app.post("/ingest/pdf", response_model=IngestResponse)
async def ingest_pdf_endpoint(
    file: Annotated[UploadFile, File(...)],
    doc_id: Annotated[str, Form(...)],
    owner_id: Annotated[str, Form(...)],
    allowed_users: Annotated[str, Form(..., description="Comma-separated user IDs, e.g. 'alice,admin'")],
    strategy: Annotated[ChunkStrategy | None, Form()] = None,
) -> IngestResponse:
    """Ingest a PDF upload with document-level ACL metadata."""
    try:
        owner = validate_user(owner_id)
        users = [validate_user(u) for u in allowed_users.split(",") if u.strip()]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_bytes = await file.read()
    try:
        chunks_indexed = ingest_pdf(
            raw_bytes,
            doc_id=doc_id,
            owner_id=owner,
            allowed_users=users,
            embedder=state.embedder,
            store=state.store,
            settings=state.settings,
            strategy=strategy,
            source_name=file.filename or doc_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(doc_id=doc_id, chunks_indexed=chunks_indexed)


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest) -> QueryResponse:
    """Run an ACL pre-filtered RAG query for `req.user_id`."""
    try:
        validate_user(req.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    retrieval = state.retriever.retrieve(
        query=req.query,
        user_id=req.user_id,
        top_k=req.top_k,
    )
    result = state.generator.generate(retrieval)
    return QueryResponse(
        answer=result.answer,
        refused=result.refused,
        sources=result.sources,
        retrieval_latency_ms=round(result.retrieval_latency_ms, 2),
        generation_latency_ms=round(result.generation_latency_ms, 2),
        e2e_latency_ms=round(result.e2e_latency_ms, 2),
    )
