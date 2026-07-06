"""Chunking layer: splits raw KB documents into retrievable passages.

Chunks are split on paragraph boundaries (blank-line-separated) rather than
a fixed token window, since these documents were authored with one coherent
idea per paragraph -- paragraph-level chunking keeps each chunk semantically
self-contained, which matters a lot for retrieval precision.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import CHUNK_MIN_CHARS, DOCUMENTS_DIR


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    paragraph_index: int

    def to_dict(self) -> dict:
        return asdict(self)


def load_documents(documents_dir: Path = DOCUMENTS_DIR) -> list[dict]:
    docs = []
    for path in sorted(documents_dir.glob("*.json")):
        docs.append(json.loads(path.read_text()))
    if not docs:
        raise FileNotFoundError(
            f"No documents found in {documents_dir}. "
            f"Run `python scripts/generate_kb_documents.py` first."
        )
    return docs


def chunk_document(doc: dict) -> list[Chunk]:
    paragraphs = [p.strip() for p in doc["body"].split("\n\n") if p.strip()]
    chunks = []
    for i, para in enumerate(paragraphs):
        if len(para) < CHUNK_MIN_CHARS:
            continue
        chunks.append(Chunk(
            chunk_id=f"{doc['doc_id']}::p{i}",
            doc_id=doc["doc_id"],
            title=doc["title"],
            category=doc["category"],
            text=para,
            paragraph_index=i,
        ))
    return chunks


def chunk_all_documents(documents_dir: Path = DOCUMENTS_DIR) -> list[Chunk]:
    docs = load_documents(documents_dir)
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc))
    return all_chunks
