"""FastAPI service exposing search and extractive Q&A over the knowledge base.

Run locally:
    uvicorn src.rag.api:app --reload --port 8001

Visit /docs for interactive Swagger UI.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .config import INDEX_PATH, TOP_K_DEFAULT
from .index import SearchIndex, build_index
from .qa import answer_question
from .retriever import search as run_search

_index: SearchIndex | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _index
    if INDEX_PATH.exists():
        _index = SearchIndex.load(INDEX_PATH)
    else:
        # Build on the fly if no persisted index exists yet -- convenient for
        # local dev; `scripts/build_index.py` persists one for faster startup.
        _index = build_index()
    yield


app = FastAPI(
    title="Knowledge Base Search API",
    description="Hybrid BM25 + LSA semantic search and extractive Q&A over internal KB articles.",
    version="1.0.0",
    lifespan=lifespan,
)


class SearchResultOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    score: float
    bm25_score: float
    lsa_score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultOut]


class Citation(BaseModel):
    doc_id: str
    title: str
    category: str


class AnswerResponse(BaseModel):
    query: str
    answer: str | None
    citation: Citation | None
    supporting_results: list[SearchResultOut]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "index_loaded": _index is not None,
        "n_chunks": len(_index.chunks) if _index else 0,
    }


@app.get("/search", response_model=SearchResponse)
def search_endpoint(
    q: str = Query(..., min_length=1, description="Search query"),
    top_k: int = Query(TOP_K_DEFAULT, ge=1, le=20),
) -> SearchResponse:
    if _index is None:
        raise HTTPException(status_code=503, detail="Search index not loaded")
    results = run_search(_index, q, top_k=top_k)
    return SearchResponse(query=q, results=[r.to_dict() for r in results])


@app.get("/ask", response_model=AnswerResponse)
def ask_endpoint(
    q: str = Query(..., min_length=1, description="Question to answer"),
    top_k: int = Query(TOP_K_DEFAULT, ge=1, le=20),
) -> AnswerResponse:
    if _index is None:
        raise HTTPException(status_code=503, detail="Search index not loaded")
    result = answer_question(_index, q, top_k=top_k)
    return AnswerResponse(
        query=q,
        answer=result.get("answer"),
        citation=result.get("citation"),
        supporting_results=result.get("supporting_results", []),
    )
