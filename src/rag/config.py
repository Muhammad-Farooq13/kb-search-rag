"""Configuration constants for the knowledge base search pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
EVAL_QUERIES_PATH = PROJECT_ROOT / "data" / "eval" / "queries.json"
INDEX_DIR = PROJECT_ROOT / "models"
INDEX_PATH = INDEX_DIR / "search_index.joblib"
EVAL_RESULTS_PATH = INDEX_DIR / "eval_results.json"

CHUNK_MIN_CHARS = 40  # discard degenerate near-empty chunks

# Hybrid retrieval score weighting: final_score = BM25_WEIGHT * bm25_norm + (1 - BM25_WEIGHT) * lsa_norm
BM25_WEIGHT = 0.55

TOP_K_DEFAULT = 5
LSA_COMPONENTS = 15  # latent dimensions for the TF-IDF/LSA semantic space (capped further at runtime if the corpus is small)
