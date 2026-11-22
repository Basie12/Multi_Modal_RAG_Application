# Multimodal RAG Platform

Production retrieval system for contract, policy, and incident documents — parsing PDFs with mixed text, scans, tables, and figures into a tenant-scoped hybrid search index, and answering questions with verifiable citations.

This repository is the evolution of a single-file Streamlit prototype into a service-shaped system: separated backend services, async ingestion through a queue, content-addressed object storage, multi-tenant retrieval with structural authorization, hybrid search with reranking, generation on managed inference, and a measured evaluation loop.

---

## Status

| Component | State | Notes |
|---|---|---|
| PDF parsing | **Working** | Text, scan-aware OCR, tables, images, clause-boundary chunking |
| Configuration | **Working** | Env-driven, validated at import |
| Structured logging | **Working** | JSON to file, readable console, context binding |
| Ingestion → Qdrant | **Working** | Dense + sparse vectors, tenant-scoped payloads |
| Tenant isolation | **Enforced** | Repository-level filter; unfiltered search raises |
| Retrieval service | **Working** | Hybrid + RRF + cross-encoder rerank |
| Generation service | **Working** | AWS Bedrock Converse, structured citations, grounding checks |
| Object storage | **Working** | Content-addressed S3/MinIO; presigned upload and download |
| Async workers | **Working** | Celery, three queues, late ack |
| API layer | **Working** | FastAPI — upload, presigned commit, job status, chat, health |
| Containerization | **Working** | Docker Compose: api, worker, redis, qdrant, minio |
| Evaluation harness | **Working** | Golden set, retrieval metrics, config A/B |
| Abstention | **Mis-tuned** | Implemented, but the threshold never fires — see Known issues |
| CI regression gate | Not built | The next piece of work |

Design document: [`docs/multimodal_rag_production_design_v2.md`](docs/)

---

## Architecture

```
            ┌──────────┐
            │  Client  │   curl · ask.sh · evaluation runner
            └────┬─────┘
                 │
          ┌──────▼────────────────────────┐
          │  FastAPI                      │
          │  POST /v1/documents           │──┐ bytes
          │  POST /v1/documents/upload-url│  │
          │  POST /v1/chat                │  │
          │  GET  /healthz /ready         │  │
          └──────┬────────────────────────┘  │
                 │ enqueue                   ▼
            ┌────▼─────┐              ┌─────────────┐
            │  Redis   │              │  S3 / MinIO │
            └────┬─────┘              │  content-   │
                 │                    │  addressed  │
          ┌──────▼──────┐             └──────┬──────┘
          │   Celery    │  parse.cpu         │ download
          │   workers   │  embed.batch  ◄────┘
          └──────┬──────┘  index.write
                 │
      parse → chunk → embed → index
                 │
                 ▼
     ┌───────────────────────────┐      ┌──────────────┐
     │   QdrantRepository        │◄─────┤  Retrieval   │
     │   mandatory tenant filter │      │  hybrid+RRF  │
     │   dense + sparse vectors  │      │  → rerank    │
     └───────────────────────────┘      └──────┬───────┘
                                               │
                                        ┌──────▼───────┐
                                        │  Generation  │
                                        │  Bedrock     │
                                        │  + citations │
                                        └──────────────┘
```

The API never parses. It lands bytes in object storage and returns `202` with a
job URL; everything expensive happens in a worker. Ingestion stages are split by
**cost profile**, not by file type, because each scales on a different signal:
text extraction is cheap, OCR is CPU-bound, vision enrichment is rate-limited,
embedding is batch-bound, reranking is GPU-bound.

---

## Corpus

The demo corpus is two public NASA–SpaceX Space Act Agreements, chosen so that
both the OCR path and the table path have real work to do. `data/` holds both, and
`IngestionPipeline.ingest_directory("data")` ingests them with `document_id` =
file name.

| | COTS (2006) | CCSC2 (2023) |
|---|---|---|
| File | `NASA_SpaceX_COTS_Space_Act_Agreement.pdf` | `NASA_SpaceX_CCSC2_Space_Act_Agreement_2023.pdf` |
| Source | [nasa.gov](https://www.nasa.gov/wp-content/uploads/2015/04/189228main_setc_nnj06ta26a.pdf) | [nasa.gov SAA reading room](https://www.nasa.gov/wp-content/uploads/static/saa/domestic/38918_SpaceX_CCSC2_SAA-UA-23-38918_Baseline_signed.pdf) (SAA-UA-23-38918, signed June 2023) |
| Kind | 48 scanned pages + a 2006 scanner OCR text layer | 24 born-digital pages |
| Exercises | **OCR**: scan detection, text layer vs Tesseract | **Tables**: the 13-milestone Starship schedule (pp. 3–5) |
| Parse (measured) | 48 pages → 105 chunks, OCR 48/48, 0 tables, ~36s | 24 pages → 120 chunks, OCR 0/24, 3 tables, <1s |

**OCR gate.** OCR used to run only when a page had fewer than `OCR_MIN_CHARS`
selectable characters. Every COTS page has a text layer, so OCR never ran and
retrieval used the scanner's noisy text (`CO_CIAL`, `AGREEM_ENT`, `$I0,000,000`).
Now a page whose largest image covers at least `OCR_SCAN_COVERAGE` (0.85) of it
is treated as a scan: Tesseract re-reads the 2× render, and `OcrRunner.prefer_ocr()`
keeps whichever reading scores better on `text_quality` (share of tokens that look
like real words or numbers). Tesseract wins unless it scores more than
`OCR_QUALITY_MARGIN` lower, comes back under half the length, or fails. On COTS it
won all 48 pages. Full-page scan images are flagged `is_page_scan` and no longer
OCR'd a second time by the image extractor, so parse time stayed flat (~36s).

Measured effect on COTS text: dollar amounts read 41 vs 39, with 0 vs 2 malformed
(`$I0,000,000`, `$12,3`); words per line 9.2 vs 5.3. **Measured effect on
retrieval: none.** On the 70-question set, Recall@5 is unchanged (0.900 hybrid,
0.944 reranked), reranked Hit@1 unchanged at 0.933, hybrid Hit@1 0.783 → 0.767
(one question net). Dense embeddings already tolerated the noise. The value is in
what generation quotes, not in what retrieval finds.

**Tables.** pdfplumber finds nothing on the COTS scan (the payment schedule is
pixels). On CCSC2 it extracts the milestone schedule as three tables. That
schedule has no header row, so `TableExtractor` no longer promotes a first row
with multi-line or long (> 60 chars) cells to column names; it used to turn
Milestone #1 into a "header".

**Golden set.** `evaluation/golden_set.jsonl` has 70 questions: the 40 COTS items
(34 answerable, 6 unanswerable) plus 30 CCSC2 items (26 answerable, 7 of them from
the milestone table; 4 unanswerable, including two traps: a milestone *payment*
under an agreement with no transfer of funds, and the contents of an Appendix 2
that is a heading with no body). Every answerable item carries a `document_id`,
and relevance is judged by document + page. COTS questions that said "this
agreement" now name the COTS agreement, so none is ambiguous across the two
contracts; the COTS unanswerables are phrased as "either agreement" and were
checked against CCSC2 too.

| Retrieval-only, 70 questions | Recall@5 | Hit@1 | MRR | COTS Recall@5 | CCSC2 Recall@5 |
|---|---|---|---|---|---|
| Hybrid (RRF) | 0.900 | 0.767 | 0.850 | 0.941 | 0.846 |
| Hybrid + rerank | 0.944 | 0.933 | 0.954 | 0.941 | 0.949 |

Reranking matters more on CCSC2 (0.846 → 0.949 Recall@5): its pages share a
long running header and boilerplate, so fused ranking alone mixes them up. The
one miss in both configs is a COTS question (assignment, `eval_020`).

> **Generation metrics for this corpus are pending a run with `USE_LLM`.**
> The figures below were measured on the previous corpus and are kept as a record
> of the design decisions they drove.

## Measured results (previous corpus)

All figures from a 24-page synthetic contract PDF (16 tables, 13 images)
producing 89 chunks, evaluated against a 39-question templated golden set.

### Ingestion — conditional OCR

| | V1 (OCR every page) | V2 (gated) |
|---|---|---|
| Wall clock | 10.4s | **2.5s** (4.2×) |
| Pages OCR'd | 24/24 | 0/24 |
| Chunks produced | 53 | **89** |

The chunk-count difference matters more than the speedup. Forcing OCR on pages
that already have selectable text replaces clean extracted text with OCR output,
losing the clause-heading structure that chunking depends on — roughly 40% of
segmentation collapsed. **OCR-everything is lossier, not just slower.**

### Retrieval — reranking and embedding model

Dense+sparse hybrid with RRF fusion, with and without a `bge-reranker-v2-m3`
cross-encoder over the top 50 candidates. The third column changes only the
embedding model.

| Metric | Dense only | + rerank, bge-large | + rerank, bge-small |
|---|---|---|---|
| Recall@5 | 0.500 | 0.794 | **0.824** |
| Recall@20 | 0.853 | 0.853 | — |
| nDCG@5 | 0.398 | 0.667 | **0.729** |
| MRR | 0.399 | 0.633 | — |
| Hit@1 | 0.265 | 0.500 | **0.618** |
| p95 latency | 24ms | ~2.0s | ~2.0s |

Two findings.

**Recall@20 is unchanged by reranking.** Hybrid retrieval already surfaces the
right evidence; the reranker adds nothing to *finding* it. What it fixes is
*ordering* — pushing correct chunks from position 12 into position 1, which
doubles Hit@1 and decides whether the model actually reads the evidence. The
2-second p95 is a real cost, not a footnote. On this corpus the ranking gain
justifies it; on a latency-sensitive deployment it would not, and `RERANK_TOP_N`
is the knob.

**The smaller embedding model won.** `bge-small-en-v1.5` (384-dim) beat
`bge-large` on every metric measured, at a quarter of the vector size and a
fraction of the encode time. The expected direction was the opposite. The
plausible reason is that reranking absorbs the work a stronger embedder would do
— once a cross-encoder reorders the top 50, the first-stage retriever only has
to get the right chunk *into* the candidate set, which both models manage. If
that holds, embedding capacity is the wrong place to spend on this corpus. It is
one corpus and one golden set, so it is a result, not a law.

nDCG@5 by content type: tables 0.954, text 0.579. Tables likely win because
their summary chunks are compact and distinctive while text chunks compete
against 24 pages of similar contract prose — a hypothesis, not yet a finding.

### Generation — Bedrock

Per query, measured on `global.anthropic.claude-sonnet-4-6` via the Bedrock
Converse API:

| | |
|---|---|
| Retrieval | 12–32ms |
| Generation | 0.9–2.8s |
| Prompt tokens | ~1,600–2,300 |
| Cost | ~$0.006 |

Four behaviours worth recording from manual runs:

- **Tables survive the round trip.** Asked what service credit applies to an SLA
  breach, the model reconstructed the full credit table across service category
  and severity, and carried both footnotes — that credits are not cumulative
  within a calendar month, and that they do not apply to client-side network
  faults or force majeure.
- **Contradictions are surfaced, not averaged.** Asked for the P1 response time,
  it found two different P1 definitions (API availability at 15 minutes, data
  pipeline at 20 minutes) plus a separate 30-minute policy acknowledgement rule,
  reported all three, and stated that the sources do not clarify whether they
  apply to the same incidents.
- **Absent facts are refused.** Asked for a CEO's annual compensation — nothing
  like it in the corpus — it refused rather than assembling something plausible
  from adjacent text.
- **Near-misses are distinguished.** Asked for a termination *notice period*, it
  found "thirty days" in a termination clause and declined to call it a notice
  period, correctly separating a post-termination export window from an advance
  notice requirement.

The last two are the interesting ones. A confidently wrong answer about a
liability cap or a notice period is worse than no answer, because it is
indistinguishable from a correct one.

---

## Known issues

**The abstention threshold is dead code.** `ABSTAIN_THRESHOLD` is 0.35, but
`bge-reranker-v2-m3` passes its logits through a sigmoid whose output on this
corpus floors around 0.50 — so the top score never falls below the threshold and
the abstention branch never executes. The refusals above come from the model
declining in its own words, not from the threshold firing. The threshold was set
on an assumed score distribution; the measured distribution invalidates it.
Fixing it means calibrating against the observed distribution rather than
picking a rounder number.

**`false_answer_rate` reads 1.000 in every recorded run.** The runs are
`--retrieval-only`, which skips the generation path where abstention lives, so
the metric has nothing to measure and degenerates. It is a harness artifact, not
a system result. A full run with generation is what produces the first real
number.

**The previous golden set was templated** (replaced for the COTS corpus). Questions were drafted from real chunks and
phrased mechanically ("What does section 11.4 say?"), which is why answerable and
unanswerable questions score close to each other — the phrasing carries signal
the content does not. Absolute values will drop once they are rewritten as a user
would ask. Relative comparisons hold, since every config saw identical questions.

---

## Quickstart

### Local, with Docker

```bash
cp .env.example .env            # then fill in the values below
docker compose -f docker/docker-compose.yml --env-file .env up -d --build
curl localhost:8000/ready
```

`--env-file .env` is not optional. Compose resolves a bare `.env` relative to the
compose file's own directory, so without the flag it reads `docker/.env` and the
project-root `.env` is silently ignored.

### Environment

```bash
# Object storage
S3_BUCKET=rag-docs
S3_ENDPOINT_URL=http://minio:9000
S3_ACCESS_KEY_ID=minioadmin
S3_SECRET_ACCESS_KEY=minioadmin

# Generation on Bedrock
LLM_PROVIDER=bedrock
BEDROCK_MODEL_ID=global.anthropic.claude-sonnet-4-6
AWS_REGION=us-east-1
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...

# Leave GENERATION_MODEL unset. It takes precedence over BEDROCK_MODEL_ID,
# so a bare model name there breaks the inference-profile lookup.
```

MinIO credentials are deliberately separate from the AWS ones. In AWS both the
bucket and Bedrock are reached through the task role, so `S3_ACCESS_KEY_ID` is
left unset and boto3's default credential chain resolves both.

`BEDROCK_MODEL_ID` needs the `global.` prefix — Claude models on Bedrock are
served through cross-region inference profiles, and the bare model id resolves
to nothing.

### Without Docker

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

brew install tesseract                        # macOS; not pip-installable
echo "TESSERACT_CMD=$(which tesseract)" >> .env
python config/settings.py                     # verify config loads
```

On Apple Silicon, confirm the interpreter is native before installing — an
x86_64 Python under Rosetta fails to build `cryptography`:

```bash
python -c "import platform; print(platform.machine())"   # want arm64
uv python install cpython-3.12-macos-aarch64             # if it says x86_64
```

### Ask

```bash
./ask.sh "What service credit applies when an SLA is breached?"
```

Prints the answer with inline citation markers, the sources behind each marker
with page and section, and the per-query metrics — citation coverage, grounding
verdict, retrieval and generation latency, token counts.

### Upload

```bash
curl -F "file=@data/NASA_SpaceX_CCSC2_Space_Act_Agreement_2023.pdf" localhost:8000/v1/documents
curl localhost:8000/v1/documents/jobs/<job_id>
```

Returns `202` immediately with a job id. For large documents, `POST
/v1/documents/upload-url` issues a presigned PUT so the bytes never transit an
API task at all, then `POST /v1/documents/commit` queues it.

### Evaluate

```bash
python -m evaluation.runner bootstrap --n 40        # draft from real chunks
# review and rewrite the drafts, then:
python -m evaluation.runner run --config-id dense_only --no-rerank --retrieval-only
python -m evaluation.runner run --config-id hybrid_rerank --retrieval-only
python -m evaluation.runner run --config-id bedrock_full        # includes generation
python -m evaluation.runner compare evaluation/results/dense_only_*.json \
                                    evaluation/results/hybrid_rerank_*.json
```

The `bedrock_full` config costs roughly $0.25 across 39 questions and is the only
one that exercises abstention, citation coverage, and grounding.

---

## Design decisions

**Tenancy is in the payload before auth exists.** Every point carries
`tenant_id`, `workspace_id`, `version_id`, `acl_principals`, and `effective_from`
from the first ingest. Adding those fields after 100k documents means a full
re-index; adding them now costs nothing.

**Authorization is structural, not procedural.** `QdrantRepository` is the only
module permitted to hold a Qdrant client. Every filter is built inside it from a
`UserContext`, and a search without a `tenant_id` must-clause raises
`TenantFilterMissing`. In a RAG system an isolation bug does not error — it
returns a fluent answer built from another tenant's contracts, so the check has
to be loud. `/v1/documents/commit` re-derives the tenant prefix from the caller's
context and rejects a client-supplied `source_uri` that points outside it;
without that, a commit could have another tenant's object ingested into this
tenant's index.

**Object storage, not local disk.** The API and the workers are separate ECS
tasks on separate hosts, so a file written to local disk is invisible to the
process that has to parse it. Compose hid this behind a shared volume until the
volume was removed deliberately to prove the architecture. Keys are
content-addressed as `{tenant_id}/originals/{sha256}.pdf`, which makes
deduplication fall out for free — re-uploading an identical contract resolves to
a key that already exists and costs one hash instead of a parse and re-embed.

**Hybrid retrieval is wired from the start.** The collection is created with
named `dense` and `sparse` vectors on the first ingest, because Qdrant cannot add
a named vector to existing points. Deferring it would have meant re-indexing
everything.

**The repository refuses a dimension mismatch.** Changing the embedding model
changes the vector width, and writing 384-dim vectors into a 1024-dim collection
fails in ways that look like a retrieval quality problem rather than a config
error. `ensure_collection` compares the live collection's width against the
configured embedder's and raises with both numbers.

**OCR replaces, never supplements.** A page gets one text source: the text layer
or OCR (`PageRecord.text_source`), never both concatenated. Concatenating both puts
near-duplicate content into one embedding and dilutes the vector.

**Retrieve on text, generate on pixels.** Images are retrieved via captions and
OCR, but the actual image bytes are passed to the multimodal model at answer
time. A diagram with no embedded text is otherwise both unretrievable and useless
if retrieved. The Bedrock Converse API takes raw bytes here, not the base64 the
Anthropic Messages API expects.

**Images dedupe on content hash, not xref.** The same logo gets a different xref
on every page it appears on, so xref-keyed dedupe extracts it 24 times.

**`/ready` treats a missing collection as ready.** The Qdrant collection does not
exist until the first ingest, so returning 503 on "collection not found" would
keep a freshly deployed task out of the load balancer permanently, and the first
ingest can only arrive through that load balancer.

**Celery is configured for correctness over throughput.** `task_acks_late` with
`task_reject_on_worker_lost` so a document whose worker dies is redelivered
rather than lost; `worker_prefetch_multiplier=1` so a long parse does not hold a
queue of short jobs hostage; `worker_max_tasks_per_child=50` because PyMuPDF and
the embedding models leak enough over time to matter.

**Evaluation relevance matches on page, not chunk ID.** Chunk IDs are a function
of the chunking config; change chunk size and every ID changes, which makes a
chunk-keyed golden set useless for exactly the comparison it exists to support.
Pages are stable across configs. Each distinct relevant page is credited once —
crediting it per matching chunk produced nDCG above 1.0.

**A cited sentence is never tested for refusal wording.** Citation coverage
previously discarded any sentence matching a refusal pattern, including one that
cited a source *and* noted a gap ("…per clause 11.4 [1], but no clause specifies
X"), which left zero factual sentences and scored a fully grounded answer at
0.00. Relatedly, coverage over zero factual sentences returns 1.0, not 0.0 — a
correct abstention is not an ungrounded answer.

**Embeddings are cached by content hash.** Contract boilerplate repeats heavily
across a portfolio; the same clause should be embedded once. Measured 50% cache
hit rate when the same document was ingested under a second tenant.

---

## Operational notes

Things that cost real time, recorded so they cost it once.

**Compose hardcodes `EMBEDDING_MODEL`.** The value is a literal in the compose
file, not `${EMBEDDING_MODEL}`, so exporting the variable in your shell has no
effect and an embedding-model A/B silently compares a config against itself. Edit
the literal or run the comparison outside compose.

**Compose does not expand `~` in volume paths.** A bind mount written as
`~/.aws:/home/app/.aws` creates a directory literally named `~` and mounts that.

**Container directories must be writable by uid 1001.** Logs, uploads, and parse
output all default to paths owned by root while the process runs unprivileged.
Scratch output goes to `/tmp/work`, and an unwritable log directory degrades to
console rather than crashing.

**Reranker detection is by name, not type.** A `NoOpReranker` subclass that did
real scoring was treated as a no-op by an `isinstance` check, silently disabling
the abstention path. The check is now `getattr(reranker, "name", "none") !=
"none"`.

**`.env` is gitignored and excluded in `.dockerignore`.** A secret that enters an
image layer persists in that layer even if a later step deletes it.

---

## Project layout

```
config/          settings.py — env-driven, validated at import
src/
  core/          models.py (typed domain objects), context.py (tenancy)
  parsing/       page_text · ocr · tables · images · chunker · pipeline
  ingestion/     embedder (pluggable) · pipeline (parse→embed→index) · state
  repositories/  qdrant_repo (sole Qdrant client) · object_store (S3/MinIO)
  retrieval/     service — hybrid, RRF, rerank
  generation/    service (Bedrock/Anthropic providers) · context_builder · citations
  workers/       app.py — Celery tasks, queue routing
  api/           main.py · deps.py · routers/ (documents, chat, health)
evaluation/      metrics · runner · golden_set.jsonl · results/
docker/          Dockerfile · docker-compose.yml
logger/          structured logging, configured once per process
exception/       pipeline exception carrying stage context
ask.sh           CLI — question in, cited answer and metrics out
```

---

## Roadmap

| Phase | Scope | State |
|---|---|---|
| 1.5 | Backend extraction, conditional OCR, typed models | ✅ |
| 2 | Identity, workspaces, document ownership | partial |
| 3 | Async ingestion — queue, workers, object storage | ✅ |
| 3.5 | Evaluation harness and recorded baseline | ✅ |
| 4 | Tenant/RBAC filtering, audit log, leak test in CI | partial |
| 5 | Hybrid + reranking, abstention threshold | ✅ / mis-tuned |
| 6 | Vision captions, table intelligence, bbox citations | partial |
| 6.5 | Effective-dated versioning, incremental re-ingestion | |
| 7 | Tracing, dashboards, cost attribution, **regression gate** | next |
| 8 | Production API | ✅ |
| 9 | Connectors, quotas, billing, governance | |

Evaluation was pulled ahead of the quality phases deliberately. Reranking adds
two seconds and a GPU to the bill; multimodal enrichment adds a per-page model
call. Both are probably worth it, but "probably" is not a number — and the
comparisons above are what turned that guess into +68% nDCG@5 at a stated cost,
and into the discovery that the larger embedding model was not worth its vector
width.

The regression gate in Phase 7 is the piece that makes the evaluation harness
load-bearing rather than decorative: the eval runs on every push and the build
fails when nDCG@5 or Recall@20 drops past a tolerance. Without it, a harness is
something you run when you remember to.

There is no frontend phase. The CLI and the evaluation runner are the interface;
a browser UI would demonstrate nothing the metrics do not.

---

## Stack

Python 3.12 · FastAPI · Celery · Redis · Qdrant · S3/MinIO · PyMuPDF ·
Tesseract · pdfplumber · fastembed · sentence-transformers · AWS Bedrock ·
Pydantic · structlog · Docker Compose

---

## Not built, and why

**Regression gate (GitHub Actions)** — next. The eval harness and the recorded
baselines exist; what's missing is running them on every push and failing the
build when nDCG@5 or Recall@20 drops past a tolerance. Until that runs
automatically, a harness is something you execute when you remember to.

**PostgreSQL** — job records live behind the job store and document metadata
lives in Qdrant payloads, so listing a tenant's documents means querying the
vector database, and the audit log does not survive a restart. Both are needed
for identity (Phase 2) and the audit trail (Phase 4). Deferred because it is
schema, migrations, and a fourth stateful service for no measurable retrieval
or generation gain.

**OpenTelemetry** — deferred, not merely unbuilt. Its value is locating latency
across service boundaries, but per-query retrieval and generation timings are
already reported separately and structlog correlates a request across the API
and the worker. It earns a collector at the traffic level where the interesting
case is a slow query that cannot be reproduced.

**RAGAS** — evaluated and declined. Its metrics are LLM-as-judge, which makes
every eval run slow, costly, and nondeterministic — poor properties for
something gating a build. The hand-rolled metrics here are also more
defensible: page-level relevance matching is inspectable, and two real bugs
were found in it (nDCG above 1.0 from double-crediting a page; a correct
abstention scored as ungrounded). Neither is findable in a library treated as
an oracle.