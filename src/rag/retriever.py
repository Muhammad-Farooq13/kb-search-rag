"""Hybrid retriever: combines BM25 and LSA cosine similarity into one ranked result list."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import BM25_WEIGHT, TOP_K_DEFAULT
from .index import SearchIndex, _min_max_normalize, score_bm25, score_lsa


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    score: float
    bm25_score: float
    lsa_score: float

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id, "doc_id": self.doc_id, "title": self.title,
            "category": self.category, "text": self.text, "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4), "lsa_score": round(self.lsa_score, 4),
        }


def search(
    index: SearchIndex, query: str, top_k: int = TOP_K_DEFAULT, bm25_weight: float = BM25_WEIGHT
) -> list[SearchResult]:
    if not query.strip():
        return []

    bm25_raw = score_bm25(index, query)
    lsa_raw = score_lsa(index, query)

    bm25_norm = _min_max_normalize(bm25_raw)
    lsa_norm = _min_max_normalize(lsa_raw)

    combined = bm25_weight * bm25_norm + (1 - bm25_weight) * lsa_norm
    ranked_idx = np.argsort(-combined)[:top_k]

    results = []
    for i in ranked_idx:
        chunk = index.chunks[i]
        results.append(SearchResult(
            chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, title=chunk.title,
            category=chunk.category, text=chunk.text, score=float(combined[i]),
            bm25_score=float(bm25_raw[i]), lsa_score=float(lsa_raw[i]),
        ))
    return results
