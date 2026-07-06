#!/usr/bin/env python3
"""Build the hybrid search index from KB documents and persist it to disk.

Run: python scripts/build_index.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.config import INDEX_DIR, INDEX_PATH  # noqa: E402
from src.rag.index import build_index  # noqa: E402


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    index = build_index()
    index.save(INDEX_PATH)
    print(f"Indexed {len(index.chunks)} chunks from the KB corpus -> {INDEX_PATH}")


if __name__ == "__main__":
    main()
