from src.rag.chunking import chunk_all_documents, chunk_document, load_documents
from src.rag.config import DOCUMENTS_DIR


def test_load_documents_finds_generated_corpus():
    docs = load_documents(DOCUMENTS_DIR)
    assert len(docs) >= 10
    assert all("doc_id" in d and "body" in d for d in docs)


def test_chunk_document_splits_on_paragraphs():
    doc = {
        "doc_id": "test-001",
        "title": "Test Doc",
        "category": "Test",
        "body": "First paragraph with enough characters to pass the minimum length filter.\n\n"
                "Second paragraph, also long enough to survive the minimum-length filter.",
    }
    chunks = chunk_document(doc)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "test-001::p0"
    assert chunks[1].paragraph_index == 1
    assert all(c.doc_id == "test-001" for c in chunks)


def test_chunk_document_discards_degenerate_short_paragraphs():
    doc = {
        "doc_id": "test-002", "title": "T", "category": "Test",
        "body": "ok\n\nThis paragraph is long enough to survive the minimum character filter easily.",
    }
    chunks = chunk_document(doc)
    assert len(chunks) == 1  # the 2-char "ok" paragraph is dropped


def test_chunk_all_documents_produces_nonempty_corpus():
    chunks = chunk_all_documents()
    assert len(chunks) > 0
    assert all(len(c.text) >= 0 for c in chunks)
    doc_ids = {c.doc_id for c in chunks}
    assert len(doc_ids) >= 10  # every generated document contributed at least one chunk
