# Architecture & Design Decisions

## Why classical IR (BM25 + LSA) instead of a hosted embedding model

This environment has no internet access to model hubs (Hugging Face,
OpenAI, Cohere, etc.) — the sandbox network allowlist covers package
registries (PyPI, npm, crates.io) and GitHub, not model-weight hosts. Rather
than write code that calls an unreachable API and claim it works, this
project uses TF-IDF + Truncated SVD (LSA) for the semantic layer, which is
a real, legitimate, fully-local technique — the same mathematical family
(latent semantic analysis) predates modern dense embeddings and still ships
in production search systems today.

**The swap point is isolated on purpose.** `index.py`'s `_build` logic and
`score_lsa` / `_lsa_query_vector` are the only places that would change to
use a hosted embedding model (e.g., replace the TF-IDF+SVD vector with an
OpenAI/Cohere/sentence-transformers embedding call) — `retriever.py`'s
hybrid combination logic, `evaluate.py`'s metrics, and the FastAPI layer are
all agnostic to where the semantic vector came from.

## Why hybrid (BM25 + LSA) instead of either alone

- **BM25 alone** misses vocabulary mismatch: a query like "how much paid
  time off for a new baby" shares almost no exact words with a document
  titled "Parental Leave Policy" that talks about "16 weeks" — BM25 would
  likely miss it or rank it low.
- **LSA alone** can drift semantically on short, keyword-heavy queries
  ("VPN timeout error") where exact term matching is actually the stronger
  signal.
- **Combining both** (min-max normalized, weighted 55/45 toward BM25) catches
  both failure modes. This is a well-established "hybrid search" pattern
  used in real systems like Elasticsearch's hybrid scoring and many
  production RAG pipelines, not a novel invention for this project.

## Why extractive answering instead of generative

Same root cause as the embedding choice: no reachable LLM API in this
environment. Rather than mock a generative response, `qa.py` returns the
actual source sentence (selected via TF-IDF similarity to the query) with
its citation. Arguably this is *more* trustworthy for an internal knowledge
base tool anyway — the user sees the exact source wording rather than a
paraphrase that could subtly misrepresent policy. `qa.py`'s docstring marks
exactly where a real LLM generation call would slot in if one were
available, without needing to change the retrieval layer at all.

## Why paragraph-level chunking, not fixed-token windows

These documents were authored with one coherent idea per paragraph. A
fixed-token sliding window (a common default in many RAG tutorials) risks
splitting a policy statement mid-sentence across two chunks, which can
seriously hurt both search precision and the accuracy of the extracted
answer. Paragraph boundaries keep each chunk semantically self-contained.
This wouldn't necessarily generalize to unstructured documents (e.g., raw
meeting transcripts) — that's flagged in Future Work.

## Why evaluation uses a hand-labeled synthetic query set

There's no public benchmark for "this specific company's internal wiki,"
so `data/eval/queries.json` was authored by hand alongside the documents,
with ground-truth relevance labels I assigned myself. Several queries
deliberately avoid the source document's exact title wording (e.g., "how
much paid time off for a new baby" for a doc titled "Parental Leave
Policy") specifically to test whether the LSA layer earns its place in the
hybrid score, rather than every query being an easy keyword match.

## Known limitations (intentionally out of scope for this repo)

- No re-ranking stage (e.g., a cross-encoder) on top of the initial hybrid
  retrieval — would improve precision further at the cost of latency
- No support for documents beyond flat JSON with a `body` field — real
  ingestion would need PDF/HTML/Confluence-export parsing
- No authentication/access-control layer — a real internal tool would need
  to respect document-level permissions (e.g., an IC shouldn't retrieve
  a leadership-only compensation document)
- Corpus is small (12 documents, 36 chunks) by design for a fast, fully
  reproducible demo — retrieval quality at 10,000+ documents would need
  re-validation, and the LSA component count would need retuning
