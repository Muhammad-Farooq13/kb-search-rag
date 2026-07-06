from src.rag.qa import answer_question, extract_best_sentence


def test_extract_best_sentence_picks_most_relevant_sentence():
    chunk = (
        "The office has free coffee every day. Employees receive 16 weeks of paid "
        "parental leave. The building opens at 8am."
    )
    best = extract_best_sentence("how many weeks of parental leave", chunk)
    assert "16 weeks" in best


def test_extract_best_sentence_handles_single_sentence_chunk():
    chunk = "This chunk has just one sentence in it."
    assert extract_best_sentence("anything", chunk) == chunk


def test_answer_question_returns_citation(index):
    result = answer_question(index, "how do I connect to the VPN")
    assert result["citation"]["doc_id"] == "it-001"
    assert result["answer"] is not None
    assert len(result["supporting_results"]) > 0


def test_answer_question_answer_is_substring_of_top_chunk(index):
    result = answer_question(index, "resetting my corporate password")
    top_chunk_text = result["supporting_results"][0]["text"]
    assert result["answer"] in top_chunk_text
