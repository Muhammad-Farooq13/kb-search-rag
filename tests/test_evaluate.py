from src.rag.evaluate import _dcg, evaluate_retrieval


def test_dcg_of_all_zeros_is_zero():
    assert _dcg([0, 0, 0]) == 0.0


def test_dcg_rewards_earlier_relevant_results():
    assert _dcg([1, 0, 0]) > _dcg([0, 1, 0]) > _dcg([0, 0, 1])


def test_evaluate_retrieval_returns_expected_keys(index):
    results = evaluate_retrieval(index, k=5)
    assert "recall_at_5" in results
    assert "mrr" in results
    assert "ndcg_at_5" in results
    assert results["n_queries"] > 0


def test_evaluate_retrieval_metrics_in_valid_range(index):
    results = evaluate_retrieval(index, k=5)
    assert 0.0 <= results["recall_at_5"] <= 1.0
    assert 0.0 <= results["mrr"] <= 1.0
    assert 0.0 <= results["ndcg_at_5"] <= 1.0


def test_evaluate_retrieval_achieves_strong_recall_on_this_corpus(index):
    """Regression guard: this hybrid retriever achieves perfect Recall@5 on the
    hand-labeled eval set as of this project's initial build. If a future
    change to chunking/scoring drops this significantly, that's a real
    regression worth investigating, not just noise."""
    results = evaluate_retrieval(index, k=5)
    assert results["recall_at_5"] >= 0.9
