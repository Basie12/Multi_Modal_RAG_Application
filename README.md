# Multimodal RAG Platform

Production-oriented retrieval system for contract, policy, and incident documents — parsing PDFs with mixed text, scans, tables, and figures into a tenant-scoped hybrid search index.

This repository is the evolution of a Streamlit prototype into a service-shaped architecture: asynchronous ingestion, multi-tenant retrieval with authorization filters, hybrid search with reranking, and a measurable evaluation loop.

---

## Status

| Component | State | Notes |
|---|---|---|
| PDF parsing | **Working** | Text, conditional OCR, tables, images, clause-boundary chunking |
| Configuration | **Working** | Env-driven, validated at startup |
| Structured logging | **Working** | JSON to file, readable console, context binding |
| Ingestion → Qdrant | **Working** | Dense + sparse vectors, tenant-scoped payloads |
| Tenant isolation | **Enforced** | Repository-level filter; unfiltered search raises |
| Retrieval service | Planned | Hybrid + RRF + rerank + abstention |
| Generation service | Planned | Multimodal LLM with structured citations |
| Async workers | Planned | Phase 3 — queue + per-page fan-out |
| API layer | Planned | Phase 1.5 target — FastAPI |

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
        │  Ingestion   │  │   Retrieval    │  (planned)
        └───────┬──────┘  └──┬─────────────┘
                │            │
    parse → chunk → embed    │  dense + sparse → RRF
                │            │  → rerank → abstain?
                ▼            ▼
        ┌────────────────────────────┐
        │   QdrantRepository         │  ← the only module holding
        │   (mandatory tenant filter)│     a Qdrant client
        └────────────────────────────┘
```

Stages are split by **cost profile**, not by file type, because each scales on a
different signal: text extraction is cheap, OCR is CPU-bound, vision
enrichment is rate-limited, embedding is batch-bound.

---

## Measured results

On a 24-page contract PDF (16 tables, 13 images):

| Change | Before | After |
|---|---|---|
| **Conditional OCR** | 10.4s (24/24 pages OCR'd) | 2.5s (0/24) — **4.2×** |
| **Chunk quality** | 53 chunks | 89 chunks |
| Table header handling | Silent corruption on merged headers | Detected, raw grid preserved |
| Image extraction | Once per page occurrence | Once per unique image (content hash) |

The chunk-count difference is the more important result. Forcing OCR on
pages that already have selectable text does not just cost time — it
replaces clean extracted text with OCR output, losing the clause-heading
structure that chunking depends on. Roughly 40% of segmentation
collapsed. OCR-everything is lossier, not just slower.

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

### Parse a document

```python
from src.parsing import ComplexPDFParser

result = ComplexPDFParser("data/contract.pdf").parse()
print(result.summary())
# pages=24 ocr=0/24 (0%) images=13 tables=16 chunks=89 in 2.6s
```

### Ingest into Qdrant

```bash
docker run -p 6333:6333 -v $(pwd)/data/qdrant:/qdrant/storage -d qdrant/qdrant
```

```python
from src.ingestion import IngestionPipeline

result = IngestionPipeline().ingest("data/contract.pdf")
print(result.summary())
# [ready] 89 chunks indexed from 24 pages (cache 0%) in 15.1s
```

Without Docker, `QdrantClient(path="./data/qdrant")` runs file-backed
locally — note that payload indexes are a no-op in local mode.

---

## Design decisions

**Tenancy is in the payload before auth exists.** Every point carries
`tenant_id`, `workspace_id`, `version_id`, `acl_principals`, and
`effective_from` from the first ingest. Adding those fields after 100k
documents means a full re-index; adding them now costs nothing.

**Authorization is structural, not procedural.** `QdrantRepository` is
the only module permitted to hold a Qdrant client. Every filter is built
inside it from a `UserContext`, and a search without a `tenant_id` clause
raises `TenantFilterMissing`. In a RAG system an isolation bug does not
error — it returns a fluent answer built from another tenant's contracts,
so the check has to be loud.

**Hybrid retrieval is wired from the start.** The collection is created
with named `dense` and `sparse` vectors even though reranking is a later
phase, because Qdrant cannot add a named vector to existing points.
Deferring it would have meant re-indexing everything.

**OCR is a fallback, never a supplement.** Where selectable text exists,
OCR output is discarded rather than concatenated. Concatenating both puts
near-duplicate content into one embedding and dilutes the vector.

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
  retrieval/     (planned) hybrid · rerank · filters
  generation/    (planned) multimodal LLM + citations
  workers/       (planned) queued per-page fan-out
logger/          structured logging, configured once per process
exception/       pipeline exception with stage context
evaluation/      (planned) golden set + metrics runner
```

---

## Roadmap

| Phase | Scope |
|---|---|
| 1.5 | Backend extraction, FastAPI, conditional OCR ✅ (parsing done) |
| 2 | Identity, workspaces, document ownership |
| 3 | Async ingestion — queue, workers, S3, Postgres |
| 3.5 | Evaluation harness and recorded baseline |
| 4 | Tenant/RBAC filtering, audit log, leak test in CI |
| 5 | Hybrid + reranking, abstention threshold |
| 6 | Vision captions, table intelligence, bbox citations |
| 6.5 | Effective-dated versioning, incremental re-ingestion |
| 7 | Tracing, dashboards, cost attribution, regression gate |
| 8 | Production API and frontend |
| 9 | Connectors, quotas, billing, governance |

Evaluation moves ahead of the quality phases deliberately: reranking adds
latency and a GPU to the bill, and multimodal enrichment adds a per-page
model call. Both are probably worth it, but "probably" is not a number.

---

## Stack

Python 3.12 · PyMuPDF · Tesseract · pdfplumber · fastembed · Qdrant ·
Pydantic · structlog

Planned: FastAPI · PostgreSQL · S3/MinIO · Celery · OpenTelemetry · RAGAS