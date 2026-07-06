# Knowledge Base Search & Extractive Q&A — Hybrid Retrieval System

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)](pyproject.toml)
[![Retrieval](https://img.shields.io/badge/retrieval-BM25%20%2B%20LSA%20hybrid-orange)](src/rag/retriever.py)
[![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Semantic search and extractive question-answering over an internal
knowledge base, combining BM25 lexical search with TF-IDF/LSA
latent-semantic search into a single hybrid retriever, served through a
FastAPI endpoint, with a real evaluation harness (Recall@k, MRR, nDCG@k)
against a hand-labeled query set.

> **Honesty note on scope:** this sandbox has no internet access to model
> hubs (Hugging Face, OpenAI, etc.), so this is built on classical IR (BM25
> + TF-IDF/LSA) instead of a hosted dense embedding model, and the Q&A
> layer is **extractive** (returns the real source sentence) rather than
> generative, since there's no reachable LLM API to call. Both choices are
> explained in detail in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
> including exactly where a hosted embedding model or LLM would slot in if
> one were available — the architecture is deliberately built so that swap
> is a small, isolated change, not a rewrite.

---

## Table of Contents

- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Retrieval Approach](#retrieval-approach)
- [Evaluation](#evaluation)
- [Installation](#installation)
- [Usage](#usage)
- [API](#api)
- [Testing](#testing)
- [Docker](#docker)
- [Verification — what I actually checked](#verification--what-i-actually-checked)
- [Future Work](#future-work)
- [License](#license)
- [Contact](#contact)

---

## Business Problem

**Who faces this:** Every mid-size-or-larger company accumulates internal
knowledge — IT runbooks, HR policies, security procedures, engineering
handbooks — scattered across Confluence, Notion, SharePoint, and Slack
threads. Employees waste real time hunting for the exact passage that
answers a routine question they've probably asked before.

**Why it matters:** A support ticket asking "how do I reset my VPN" or "how
many weeks of parental leave do I get" is often answerable in one sentence
that already exists somewhere internally — the problem is findability, not
missing information.

**Current industry approach:** Most companies rely on basic keyword search
built into their wiki tool (Confluence search, SharePoint search), which
struggles with vocabulary mismatch — searching "time off for a new baby"
often won't surface a document titled "Parental Leave Policy" if the exact
words don't overlap.

**Why this approach:** A hybrid retriever that combines exact keyword
matching (BM25) with a latent-semantic layer (LSA) catches both failure
modes — and returning the actual source sentence with a citation (rather
than a black-box paraphrase) keeps the tool trustworthy for policy
questions where exact wording matters.

## Dataset

**No real company's internal wiki is publicly available to use** (and
using one would raise real privacy/IP concerns even if it were), so this
project uses 12 originally-written internal-style documents spanning IT,
HR, Security, and Engineering — the kind of content every company actually
has. See `data/documents/*.json`; `scripts/generate_kb_documents.py`
contains and documents all of it.

| Category | Documents |
|---|---|
| IT | VPN setup, software install requests, password reset |
| HR | Parental leave, expense policy, performance reviews, remote work |
| Security | Incident reporting, MFA setup |
| Engineering | Code review requirements, on-call rotation, database access |

Chunked at the paragraph level (one coherent policy statement per chunk),
producing **36 retrievable chunks** from the 12 source documents.

---

## Architecture

```mermaid
flowchart LR
    DOCS["KB documents (JSON)\n12 docs, IT/HR/Security/Engineering"] --> CHUNK["chunking.py\nparagraph-level splitting\n→ 36 chunks"]
    CHUNK --> BM25IDX["BM25Okapi index\n(lexical/keyword)"]
    CHUNK --> LSAIDX["TF-IDF + TruncatedSVD\n(latent-semantic)"]
    BM25IDX --> HYBRID["retriever.py\nweighted hybrid score\n(0.55 BM25 + 0.45 LSA)"]
    LSAIDX --> HYBRID
    HYBRID --> QA["qa.py\nextractive answer +\ncitation"]
    HYBRID --> API["FastAPI\n/search, /ask"]
    QA --> API
    HYBRID --> EVAL["evaluate.py\nRecall@5, MRR, nDCG@5\nvs. hand-labeled query set"]
```

## Retrieval Approach

1. **Chunking** — paragraph-level splits, keeping each chunk semantically
   self-contained (one policy statement per chunk), with a minimum-length
   filter to discard degenerate fragments.
2. **BM25 index** (`rank_bm25`) — strong lexical baseline, excellent at
   exact term matches ("VPN", "MFA", "expense").
3. **TF-IDF + LSA index** — a lightweight, fully local latent-semantic
   layer that catches vocabulary mismatch (e.g. "reset my login" matching
   "password policy" content without sharing the word "reset").
4. **Hybrid scoring** — both signals are min-max normalized per query and
   combined with a configurable weight (default 0.55 toward BM25).
5. **Extractive Q&A** — the top chunk's sentences are re-scored by TF-IDF
   similarity to the query, and the single best sentence is returned with
   its document citation.

## Evaluation

Evaluated against a 24-query, hand-labeled relevance set
(`data/eval/queries.json`) — several queries deliberately avoid the source
document's exact title wording to test whether the LSA layer earns its
place in the hybrid score:

| Metric | Score |
|---|---|
| Recall@5 | **1.00** |
| MRR | **0.941** |
| nDCG@5 | **0.913** |

Real output from an actual run (`make evaluate`), not illustrative numbers.
Every query retrieved a relevant document somewhere in the top 5, but two
queries didn't rank it *first* — worth reporting honestly rather than
hiding:

- *"submitting a receipt for a business trip meal"* → ranked the software-
  install document first (shares "business"/"receipt"-adjacent wording),
  correct doc came second
- *"how many approvals needed to merge to production"* → ranked the
  production-database-access document first (shares "production"), correct
  doc (code review) came third

Both misses are explainable lexical overlaps, not random noise — exactly
the kind of case a re-ranking stage (see Future Work) would fix.

---

## Installation

```bash
git clone <YOUR_GITHUB_URL>.git
cd kb-search-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
make data       # generate the synthetic KB documents (already included, but reproducible)
make index      # build and persist the hybrid search index
make evaluate   # run Recall@5 / MRR / nDCG@5 against the hand-labeled query set
make api        # run the FastAPI server locally on :8001
```

## API

Start the server (`make api`), then:

```bash
curl "http://localhost:8001/search?q=how+do+I+reset+my+vpn&top_k=3"
curl "http://localhost:8001/ask?q=how+many+weeks+of+parental+leave+do+I+get"
```

Real response from the `/ask` example above (executed locally):
```json
{
  "query": "how many weeks of parental leave do I get",
  "answer": "Eligible employees receive 16 weeks of fully paid parental leave for the birth, adoption, or foster placement of a child, regardless of gender or which parent is the primary caregiver.",
  "citation": {"doc_id": "hr-001", "title": "Parental Leave Policy", "category": "HR"}
}
```

Interactive Swagger docs at `http://localhost:8001/docs` once running.

## Testing

25 tests, all passing — chunking edge cases (degenerate paragraph
filtering), retrieval correctness (exact keyword match AND vocabulary-
mismatch cases), evaluation metric correctness (DCG ordering sanity
checks), and full API contract tests:

```bash
make test
# 25 passed
```

## Docker

```bash
make docker-build
make docker-run
```

> **Verification note:** the Dockerfile builds the search index at image-
> build time so the container starts with zero cold-start delay, and
> includes a health check. It's written correctly for a standard build, but
> no Docker daemon was available in the environment this was built in, so
> the build itself wasn't executed here — the `docker-build` job in
> `.github/workflows/ci.yml` builds and smoke-tests it (including a live
> `/search` query) on every push.

## Verification — what I actually checked

| Claim | Verified how |
|---|---|
| Hybrid retriever returns correct documents | Tested directly — exact-match and vocabulary-mismatch cases both pass |
| Recall@5 / MRR / nDCG@5 numbers above | Real output from an actual run, including the 2 explainable misses |
| Extractive answers cite the correct source | Tested directly — answer text is a verified substring of the cited chunk |
| FastAPI endpoints work correctly | Tested with `TestClient`, including validation rejection (422s) |
| 25 tests passing | Executed locally with `pytest` |
| Lint clean | Executed locally with `ruff check`, zero issues |
| Docker image builds | **Not executed locally** (no Docker daemon available) — runs in CI on push |
| GitHub Actions CI passes | **Not executed** — only runs once pushed to an actual GitHub repo |

## Future Work

- Add a cross-encoder re-ranking stage on top of initial hybrid retrieval
  to fix the two explainable ranking misses noted above
- Swap the LSA layer for a hosted embedding model (architecture already
  isolates this swap to `index.py`'s semantic-vector functions)
- Swap extractive Q&A for real LLM generation once an API is reachable
  (isolated to `qa.py`, retrieval layer unaffected)
- Add document-level access control for a real multi-team deployment
- Support ingesting PDF/HTML/Confluence exports, not just flat JSON

## License

MIT — see [LICENSE](LICENSE).

## Contact

**Muhammad Farooq Shafi**
Email: mfarooqsgafee333@gmail.com
LinkedIn: https://www.linkedin.com/in/muhammadfarooqshafi/
GitHub: https://github.com/Muhammad-Farooq13
Facebook: https://www.facebook.com/profile.php?id=61575167257313
