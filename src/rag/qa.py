"""Extractive answering: surfaces the single most relevant sentence from the
top retrieved chunk, plus a citation, rather than generating free-form text.

WHY EXTRACTIVE, NOT GENERATIVE: this environment has no access to a hosted
LLM API for generation, so rather than fake a generative answer, this
returns the actual source sentence verbatim with its citation -- which is
also, honestly, often *more* trustworthy for an internal knowledge base tool
than a paraphrase, since the user can see the exact source wording. See
`docs/ARCHITECTURE.md` for exactly where a real LLM call would slot in if
one were available (`generate.py` is stubbed for that purpose).
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import TOP_K_DEFAULT
from .index import SearchIndex
from .retriever import SearchResult, search

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return sentences if sentences else [text]


def extract_best_sentence(query: str, chunk_text: str) -> str:
    """Pick the sentence within a chunk most similar to the query (TF-IDF cosine)."""
    sentences = _split_sentences(chunk_text)
    if len(sentences) == 1:
        return sentences[0]

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform(sentences + [query])
    except ValueError:
        # Degenerate case: e.g. query has no vocabulary overlap with the chunk at all
        return sentences[0]

    query_vec = matrix[-1]
    sentence_vecs = matrix[:-1]
    sims = cosine_similarity(query_vec, sentence_vecs)[0]
    best_idx = int(sims.argmax())
    return sentences[best_idx]


def answer_question(index: SearchIndex, query: str, top_k: int = TOP_K_DEFAULT) -> dict:
    results = search(index, query, top_k=top_k)
    if not results:
        return {
            "answer": None,
            "citation": None,
            "supporting_results": [],
            "message": "No indexed documents matched this query.",
        }

    top_result: SearchResult = results[0]
    best_sentence = extract_best_sentence(query, top_result.text)

    return {
        "answer": best_sentence,
        "citation": {
            "doc_id": top_result.doc_id,
            "title": top_result.title,
            "category": top_result.category,
        },
        "supporting_results": [r.to_dict() for r in results],
    }
