"""Evaluate retrieval quality against the hand-labeled synthetic query set.

Metrics computed (standard IR metrics, all at the document level -- a
chunk counts as a hit if it belongs to a relevant doc_id):

  Recall@k  -- fraction of queries where at least one relevant doc appears
              in the top-k results
  MRR       -- Mean Reciprocal Rank of the first relevant result
  nDCG@k    -- normalized Discounted Cumulative Gain, rewarding relevant
              results appearing earlier in the ranking

Run: python -m src.rag.evaluate
"""
from __future__ import annotations

import json

import numpy as np

from .config import EVAL_QUERIES_PATH, EVAL_RESULTS_PATH
from .index import SearchIndex, build_index
from .retriever import search


def _dcg(relevances: list[int]) -> float:
    return sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances))


def evaluate_retrieval(index: SearchIndex, k: int = 5) -> dict:
    with open(EVAL_QUERIES_PATH) as fh:
        eval_set = json.load(fh)["queries"]

    reciprocal_ranks = []
    recall_hits = []
    ndcgs = []
    per_query_results = []

    for item in eval_set:
        query = item["query"]
        relevant = set(item["relevant_doc_ids"])

        results = search(index, query, top_k=k)
        result_doc_ids = [r.doc_id for r in results]

        relevances = [1 if doc_id in relevant else 0 for doc_id in result_doc_ids]
        hit = 1 if any(relevances) else 0
        recall_hits.append(hit)

        rank = next((i + 1 for i, rel in enumerate(relevances) if rel), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

        ideal_relevances = sorted(relevances, reverse=True)
        dcg = _dcg(relevances)
        idcg = _dcg(ideal_relevances)
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        per_query_results.append({
            "query": query, "relevant_doc_ids": list(relevant),
            "retrieved_doc_ids": result_doc_ids, "hit": bool(hit),
            "reciprocal_rank": round(reciprocal_ranks[-1], 4),
        })

    summary = {
        "k": k,
        "n_queries": len(eval_set),
        f"recall_at_{k}": round(float(np.mean(recall_hits)), 4),
        "mrr": round(float(np.mean(reciprocal_ranks)), 4),
        f"ndcg_at_{k}": round(float(np.mean(ndcgs)), 4),
        "per_query": per_query_results,
    }
    return summary


def main() -> None:
    index = build_index()
    k = 5
    results = evaluate_retrieval(index, k=k)
    with open(EVAL_RESULTS_PATH, "w") as fh:
        json.dump(results, fh, indent=2)

    print(f"Evaluated {results['n_queries']} queries at k={k}")
    print(f"  Recall@{k}: {results[f'recall_at_{k}']}")
    print(f"  MRR: {results['mrr']}")
    print(f"  nDCG@{k}: {results[f'ndcg_at_{k}']}")

    misses = [q for q in results["per_query"] if not q["hit"]]
    if misses:
        print(f"\n{len(misses)} query miss(es):")
        for m in misses:
            print(f"  '{m['query']}' -> expected {m['relevant_doc_ids']}, got {m['retrieved_doc_ids']}")

    print(f"\nSaved detailed results -> {EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
