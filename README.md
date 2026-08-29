# Multimodal RAG Platform

Production-oriented retrieval system for contract, policy, and incident documents — parsing PDFs with mixed text, scans, tables, and figures into a tenant-scoped hybrid search index, and answering questions with verifiable citations.

This repository is the evolution of a Streamlit prototype into a service-shaped architecture: separated backend services, multi-tenant retrieval with authorization filters, hybrid search with reranking, and a measured evaluation loop.

---

## Status

| Component | State | Notes |
|---|---|---|
| PDF parsing | **Working** | Text, conditional OCR, tables, images, clause-boundary chunking |
| Configuration | **Working** | Env-driven, validated at startup |
| Structured logging | **Working** | JSON to file, readable console, context binding |
| Ingestion → Qdrant | **Working** | Dense + sparse vectors, tenant-scoped payloads |
| Tenant isolation | **Enforced** | Repository-level filter; unfiltered search raises |
| Retrieval service | **Working** | Hybrid + RRF + cross-encoder rerank + abstention |
| Generation service | **Working** | Multimodal LLM, structured citations, grounding checks |
| Evaluation harness | **Working** | Golden set, retrieval metrics, config A/B |
| Async workers | Planned | Phase 3 — queue + per-page fan-out |
| API layer | Planned | Phase 8 — FastAPI |

Design document: [`docs/multimodal_rag_production_design.md`](docs/)

---

## Architecture

```
                 ┌──────────────┐
                 │   Client     │
                 └──────┬───────┘
                        │
                 ┌──────▼───────┐
                 │  API Layer   │  (planned)
                 └──┬────────┬──┘
                    │        │
        ┌───────────▼──┐  ┌──▼─────────────┐
        │  Ingestion   │  │   Retrieval    │
        └───────┬──────┘  └──┬─────────────┘
                │            │
    parse → chunk → embed    │  dense + sparse → RRF
                │            │  → rerank → abstain?
                │            ▼
                │      ┌──────────────┐
                │      │  Generation  │
                │      │ + citations  │
                │      └──────┬───────┘
                ▼             │
        ┌─────────────────────▼──────┐
        │   QdrantRepository         │  ← the only module holding
        │   (mandatory tenant filter)│     a Qdrant client
        └────────────────────────────┘
```

Stages are split by **cost profile**, not by file type, because each scales on a
different signal: text extraction is cheap, OCR is CPU-bound, vision
enrichment is rate-limited, embedding is batch-bound, reranking is GPU-bound.

---

## Measured results

All figures from a 24-page contract PDF (16 tables, 13 images) producing 89
chunks, evaluated against a 39-question golden set.

### Ingestion — conditional OCR

| | V1 (OCR every page) | V2 (gated) |
|---|---|---|
| Wall clock | 10.4s | **2.5s** (4.2×) |
| Pages OCR'd | 24/24 | 0/24 |
| Chunks produced | 53 | **89** |

The chunk-count difference matters more than the speedup. Forcing OCR on
pages that already have selectable text replaces clean extracted text with
OCR output, losing the clause-heading structure that chunking depends on —
roughly 40% of segmentation collapsed. **OCR-everything is lossier, not
just slower.**

### Retrieval — reranking

Dense+sparse hybrid with RRF fusion, compared with and without a
`bge-reranker-v2-m3` cross-encoder over the top 50 candidates.

| Metric | Dense only | + Reranking | Δ |
|---|---|---|---|
| Recall@5 | 0.500 | 0.794 | **+59%** |
| Recall@20 | 0.853 | 0.853 | 0% |
| nDCG@5 | 0.398 | 0.667 | **+68%** |
| MRR | 0.399 | 0.633 | +59% |
| Hit@1 | 0.265 | 0.500 | **+89%** |
| p95 latency | 24ms | 2042ms | +85× |

**Recall@20 is unchanged.** Hybrid retrieval already surfaces the right
evidence; the reranker adds nothing to *finding* it. What it fixes is
*ordering* — pushing correct chunks from position 12 into position 1, which
doubles Hit@1 and decides whether the model actually reads the evidence.

The 2-second p95 is a real cost, not a footnote. On this corpus the ranking
gain justifies it; on a latency-sensitive deployment it would not, and
`RERANK_TOP_N` is the knob.

nDCG@5 by content type: tables 0.954, text 0.579. Tables likely win because
their summary chunks are compact and distinctive while text chunks compete
against 24 pages of similar contract prose — a hypothesis, not yet a finding.

### Generation behaviour

Two hard cases from manual testing with `claude-sonnet-4-6`:

- Asked for a *termination notice period*, the system found "thirty days" in
  a termination clause and **declined to call it a notice period**,
  correctly distinguishing a post-termination export window from an advance
  notice requirement.
- Asked for a *limitation of liability* clause not present in the corpus, it
  **refused** rather than assembling something plausible from adjacent text.

Both are the abstention path working. A confidently wrong answer about a
liability cap is worse than no answer, because it is indistinguishable from
a correct one.

### Caveats

The golden set was drafted from real chunks and uses templated question
phrasing, so absolute values will drop once questions are rewritten as a
user would ask them. The relative comparison holds — both configs saw
identical questions. Abstention metrics are not yet measured end to end;
the retrieval-only runs above skip the generation path where abstention
lives.

---

## Quickstart

```bash
# Python 3.12
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# Tesseract binary (not pip-installable)
brew install tesseract              # macOS

cp .env.example .env
echo "TESSERACT_CMD=$(which tesseract)" >> .env
python config/settings.py           # verify config loads
```

For generation, add to `.env`:

```
GENERATION_MODEL=claude-sonnet-4-6
LLM_API_KEY=sk-ant-...
```

### Parse

```python
from src.parsing import ComplexPDFParser

result = ComplexPDFParser("data/contract.pdf").parse()
print(result.summary())
# pages=24 ocr=0/24 (0%) images=13 tables=16 chunks=89 in 2.6s
```

### Ingest and ask

```python
from qdrant_client import QdrantClient
from src.ingestion import IngestionPipeline
from src.repositories.qdrant_repo import QdrantRepository
from src.retrieval import RetrievalService
from src.generation import GenerationService
from src.core.context import single_tenant, system_context

repo = QdrantRepository(client=QdrantClient(path="./data/qdrant"))
ing = IngestionPipeline(repository=repo)
ing.ingest("data/contract.pdf", ctx=single_tenant("contracts", "v1"))

gen = GenerationService(retrieval=RetrievalService(repository=repo))
answer = gen.answer("What is the notice period for termination?", system_context())
print(answer.rendered())
```

For a real server (payload indexes are a no-op in local mode):

```bash
docker run -p 6333:6333 -v $(pwd)/data/qdrant:/qdrant/storage -d qdrant/qdrant
```

### Evaluate

```bash
python -m evaluation.runner bootstrap --n 40          # draft from real chunks
# review and rewrite the drafts, then:
python -m evaluation.runner run --config-id dense_only --no-rerank --retrieval-only
python -m evaluation.runner run --config-id hybrid_rerank --retrieval-only
python -m evaluation.runner compare evaluation/results/dense_only_*.json \
                                    evaluation/results/hybrid_rerank_*.json
```

---

## Design decisions

**Tenancy is in the payload before auth exists.** Every point carries
`tenant_id`, `workspace_id`, `version_id`, `acl_principals`, and
`effective_from` from the first ingest. Adding those fields after 100k
documents means a full re-index; adding them now costs nothing.

**Authorization is structural, not procedural.** `QdrantRepository` is the
only module permitted to hold a Qdrant client. Every filter is built inside
it from a `UserContext`, and a search without a `tenant_id` clause raises
`TenantFilterMissing`. In a RAG system an isolation bug does not error — it
returns a fluent answer built from another tenant's contracts, so the check
has to be loud.

**Hybrid retrieval is wired from the start.** The collection is created with
named `dense` and `sparse` vectors from the first ingest, because Qdrant
cannot add a named vector to existing points. Deferring it would have meant
re-indexing everything.

**OCR is a fallback, never a supplement.** Where selectable text exists, OCR
output is discarded rather than concatenated. Concatenating both puts
near-duplicate content into one embedding and dilutes the vector.

**Retrieve on text, generate on pixels.** Images are retrieved via captions
and OCR, but the actual image bytes are passed to the multimodal model at
answer time. A diagram with no embedded text is otherwise both unretrievable
and useless if retrieved.

**Abstention is honoured, not overridden.** When the top rerank score falls
below threshold, generation returns that refusal as the answer rather than
producing something plausible from weak evidence.

**Evaluation relevance matches on page, not chunk ID.** Chunk IDs are a
function of the chunking config; change chunk size and every ID changes,
which makes a chunk-keyed golden set useless for exactly the comparison it
exists to support. Pages are stable across configs.

**Embeddings are cached by content hash.** Contract boilerplate repeats
heavily across a portfolio; the same clause should be embedded once.
Measured 50% cache hit rate when the same document was ingested under a
second tenant.

---

## Project layout

```
config/          settings.py — env-driven, validated at import
src/
  core/          models.py (typed domain objects), context.py (tenancy)
  parsing/       page_text · ocr · tables · images · chunker · pipeline
  ingestion/     embedder (pluggable) · pipeline (parse→embed→index)
  repositories/  qdrant_repo — the only Qdrant client holder
  retrieval/     service — hybrid, rerank, abstention
  generation/    service · context_builder · citations
  workers/       (planned) queued per-page fan-out
  api/           (planned) FastAPI routers
evaluation/      metrics · runner · golden_set.jsonl · results/
logger/          structured logging, configured once per process
exception/       pipeline exception with stage context
```

Empty directories under `src/` are scaffolded deliberately — they mark the
architecture's shape and get filled at the phase that needs them.

---

## Roadmap

| Phase | Scope | State |
|---|---|---|
| 1.5 | Backend extraction, conditional OCR, typed models | ✅ |
| 2 | Identity, workspaces, document ownership | |
| 3 | Async ingestion — queue, workers, S3, Postgres | |
| 3.5 | Evaluation harness and recorded baseline | ✅ |
| 4 | Tenant/RBAC filtering, audit log, leak test in CI | partial |
| 5 | Hybrid + reranking, abstention threshold | ✅ |
| 6 | Vision captions, table intelligence, bbox citations | partial |
| 6.5 | Effective-dated versioning, incremental re-ingestion | |
| 7 | Tracing, dashboards, cost attribution, regression gate | |
| 8 | Production API and frontend | |
| 9 | Connectors, quotas, billing, governance | |

Evaluation was pulled ahead of the quality phases deliberately. Reranking
adds 2 seconds and a GPU to the bill; multimodal enrichment adds a per-page
model call. Both are probably worth it, but "probably" is not a number — and
the reranking comparison above is what turned that guess into +68% nDCG@5 at
a stated cost.

---

## Stack

Python 3.12 · PyMuPDF · Tesseract · pdfplumber · fastembed · Qdrant ·
sentence-transformers · Pydantic · structlog

Planned: FastAPI · PostgreSQL · S3/MinIO · Celery · OpenTelemetry · RAGAS