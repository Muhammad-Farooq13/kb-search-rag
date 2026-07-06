"""Builds and queries a hybrid lexical + latent-semantic search index.

Two complementary retrieval signals are combined:

  1. BM25 (rank_bm25) -- a strong lexical/keyword-matching baseline, the
     same family of algorithm underlying Elasticsearch's default scoring.
     Excellent at exact term matches (e.g. "VPN", "MFA", "expense").

  2. TF-IDF + Truncated SVD (LSA) cosine similarity -- a lightweight latent-
     semantic layer that can match related wording even without exact term
     overlap (e.g. "reset my login" matching a passage about "password
     policy" without sharing the word "reset").

Scores from both are min-max normalized per-query and combined with a
configurable weight. This hybrid approach is a well-established, real
production pattern (used by e.g. Elasticsearch's "hybrid search" and many
RAG systems) precisely because lexical and latent-semantic retrieval catch
different failure modes of the other.

NOTE ON SCOPE: this environment has no internet access to model hubs
(Hugging Face, OpenAI, etc.), so a hosted dense embedding model is not used
here. `retriever.py` is structured so that swapping in a real embedding
model later only requires replacing `_build_lsa_index` / `_lsa_query_vector`
-- the BM25 half, evaluation harness, and API are unaffected by that swap.
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import Chunk, chunk_all_documents
from .config import INDEX_PATH, LSA_COMPONENTS


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


@dataclass
class SearchIndex:
    chunks: list[Chunk]
    bm25: BM25Okapi
    tfidf_vectorizer: TfidfVectorizer
    svd: TruncatedSVD
    lsa_matrix: np.ndarray  # (n_chunks, n_components), L2-normalized rows

    def save(self, path=INDEX_PATH) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path=INDEX_PATH) -> SearchIndex:
        return joblib.load(path)


def build_index(chunks: list[Chunk] | None = None) -> SearchIndex:
    chunks = chunks if chunks is not None else chunk_all_documents()
    texts = [c.text for c in chunks]

    tokenized = [_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)

    tfidf_vectorizer = TfidfVectorizer(stop_words="english", min_df=1)
    tfidf_matrix = tfidf_vectorizer.fit_transform(texts)

    n_components = min(LSA_COMPONENTS, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
    n_components = max(n_components, 2)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    lsa_matrix = svd.fit_transform(tfidf_matrix)
    norms = np.linalg.norm(lsa_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    lsa_matrix = lsa_matrix / norms

    return SearchIndex(
        chunks=chunks, bm25=bm25, tfidf_vectorizer=tfidf_vectorizer,
        svd=svd, lsa_matrix=lsa_matrix,
    )


def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def score_bm25(index: SearchIndex, query: str) -> np.ndarray:
    return np.array(index.bm25.get_scores(_tokenize(query)))


def score_lsa(index: SearchIndex, query: str) -> np.ndarray:
    query_tfidf = index.tfidf_vectorizer.transform([query])
    query_lsa = index.svd.transform(query_tfidf)
    norm = np.linalg.norm(query_lsa)
    if norm > 0:
        query_lsa = query_lsa / norm
    return cosine_similarity(query_lsa, index.lsa_matrix)[0]
