from src.rag.retriever import search


def test_search_returns_requested_top_k(index):
    results = search(index, "how do I reset my password", top_k=3)
    assert len(results) == 3


def test_search_empty_query_returns_no_results(index):
    assert search(index, "") == []
    assert search(index, "   ") == []


def test_search_retrieves_correct_document_for_clear_keyword_match(index):
    results = search(index, "connecting to the corporate VPN", top_k=1)
    assert results[0].doc_id == "it-001"


def test_search_handles_vocabulary_mismatch_via_lsa(index):
    """Query deliberately avoids the document's exact title wording ('parental
    leave', 'weeks') to check the semantic (LSA) layer contributes, not just
    keyword overlap alone."""
    results = search(index, "how much paid time off for a new baby", top_k=3)
    doc_ids = [r.doc_id for r in results]
    assert "hr-001" in doc_ids


def test_search_scores_are_sorted_descending(index):
    results = search(index, "expense reimbursement receipt", top_k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_result_includes_component_scores(index):
    results = search(index, "on-call incident response", top_k=1)
    result = results[0]
    assert hasattr(result, "bm25_score")
    assert hasattr(result, "lsa_score")
    assert 0.0 <= result.score <= 1.0
