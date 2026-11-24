# Multimodal RAG Platform

Retrieval-augmented question answering over contracts: PDFs with text, tables,
scans and figures are parsed into a tenant-scoped hybrid search index, and
questions are answered with numbered citations that are checked against the
sources.

The repository grew out of a single-file Streamlit prototype into a
service-shaped system: a FastAPI service, a Celery worker, content-addressed
object storage, multi-tenant retrieval with structural authorization, hybrid
dense + sparse search with cross-encoder reranking, generation on AWS Bedrock (or
Anthropic / OpenAI), and an evaluation harness with a hand-written golden set.

The demo corpus is two recent public NASA–SpaceX Space Act Agreements (2022 and
2023).

---

## Contents

- [Status](#status)
- [How it works](#how-it-works)
- [Corpus](#corpus)
- [Results](#results)
- [Quickstart](#quickstart)
- [Using the API](#using-the-api)
- [The walkthrough notebook](#the-walkthrough-notebook)
- [Evaluation](#evaluation)
- [Configuration reference](#configuration-reference)
- [Tests and CI](#tests-and-ci)
- [Adding your own documents](#adding-your-own-documents)
- [Design decisions](#design-decisions)
- [Known issues](#known-issues)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Roadmap](#roadmap)
- [Not built, and why](#not-built-and-why)
- [Earlier measurements](#earlier-measurements)
- [Stack](#stack)
- [Data sources](#data-sources)

---

## Status

| Component | State | Notes |
|---|---|---|
| PDF parsing | **Working** | Text layer, scan-aware OCR, tables, images, clause-boundary chunking |
| Configuration | **Working** | Env-driven (`.env` + environment), validated at import |
| Structured logging | **Working** | structlog; readable console locally, JSON when deployed |
| Ingestion → Qdrant | **Working** | Dense + sparse named vectors, tenant-scoped payloads, embedding cache |
| Tenant isolation | **Enforced, tested** | One repository builds every filter; a search without a tenant filter raises; point ids are per tenant and workspace |
| Retrieval | **Working** | Dense + sparse, RRF fusion, `bge-reranker-v2-m3` cross-encoder |
| Generation | **Working** | Bedrock Converse / Anthropic / OpenAI, numbered citations, coverage check |
| Object storage | **Working** | Content-addressed S3 / MinIO, presigned upload |
| Async ingestion | **Working** | Celery, one `ingest.document` task on the `parse.cpu` queue, late ack |
| API | **Working** | Upload, presigned commit, job status, chat, streamed chat, search-only, health |
| Containers | **Working** | Compose: api, worker, redis, qdrant, minio (+ bucket init), postgres |
| Evaluation harness | **Working** | 60-question golden set, retrieval metrics, config A/B, CLI |
| Tests + CI | **Working** | 131 pytest tests and a ruff error check on every PR (GitHub Actions) |
| Authentication | **Placeholder** | Locally no token is needed; elsewhere any bearer token is accepted unverified — see [Known issues](#known-issues) |
| Abstention | **Calibrated** | Threshold measured on all 60 questions (0.39 on the reranker's probability); catches off-topic questions only — see [Abstention](#abstention) |
| Eval regression gate | Not built | CI runs tests, not the eval; see [Roadmap](#roadmap) |

---

## How it works

```
            ┌──────────┐
            │  Client  │   curl · ask.sh · evaluation runner · notebook
            └────┬─────┘
                 │
          ┌──────▼─────────────────────────────┐
          │  FastAPI                           │
          │  POST /v1/documents                │──┐ bytes
          │  POST /v1/documents/upload-url     │  │
          │  POST /v1/documents/commit         │  │
          │  GET  /v1/documents/jobs/{job_id}  │  │
          │  POST /v1/chat   /stream   /search │  │
          │  GET  /health    /ready            │  │
          └──────┬─────────────────────────────┘  │
                 │ enqueue ingest.document        ▼
            ┌────▼─────┐                   ┌─────────────┐
            │  Redis   │                   │  S3 / MinIO │
            └────┬─────┘                   │  {tenant}/  │
                 │                         │  originals/ │
          ┌──────▼──────┐   download       │  {sha256}   │
          │   Celery    │◄─────────────────┴─────────────┘
          │   worker    │   queue: parse.cpu
          └──────┬──────┘
                 │  parse → chunk → embed → index
                 ▼
     ┌───────────────────────────┐      ┌──────────────┐
     │   QdrantRepository        │◄─────┤  Retrieval   │
     │   mandatory tenant filter │      │  dense+sparse│
     │   dense + sparse vectors  │      │  RRF → rerank│
     └───────────────────────────┘      └──────┬───────┘
                                               │
                                        ┌──────▼───────┐
                                        │  Generation  │
                                        │  + citations │
                                        └──────────────┘
```

The API never parses. It stores the bytes in object storage and returns `202`
with a job id; everything expensive happens in the worker.

### Ingestion, stage by stage

| Stage | Module | What it does |
|---|---|---|
| Page text | `src/parsing/page_text.py` | PyMuPDF text layer per page; renders a page only when OCR will run |
| OCR gate | `src/parsing/ocr.py` | Tesseract runs when a page has < `OCR_MIN_CHARS` characters and no real words (a short layer with words, such as a figure caption, is kept), **or** is a scan (one image covers ≥ `OCR_SCAN_COVERAGE` of it). On a scan with a text layer, the better of the two readings by `text_quality` is kept. A page always has exactly one text source. |
| Images and figures | `src/parsing/images.py`, `src/parsing/figures.py` | Embedded images, deduplicated by content hash, tiny/thin ones filtered, full-page scans flagged `is_page_scan` and not OCR'd twice. Images the document numbers ("Figure N:") get their printed caption and a rendering of the figure, and become **image chunks** (caption + OCR text for retrieval, `image_uri` for the model); structures, carton art and drawings without a caption do not |
| Tables | `src/parsing/tables.py` | pdfplumber; markdown + CSV per table; row 0 is promoted to column names only when it looks like labels |
| Chunking | `src/parsing/chunker.py`, `src/parsing/outline.py` | Splits on section headings — from the document's own contents list when it has one (FDA labels), otherwise a clause pattern (`ARTICLE 4`, `7.3`, `12.`) — packs to `CHUNK_SIZE_TOKENS` with overlap, and labels every chunk with the section it belongs to (carried across chunk and page breaks) in a contextual prefix: document title, page, section |
| Embedding | `src/ingestion/embedder.py` | fastembed: dense (`bge-small-en-v1.5`, 384-dim) + sparse (BM25); cached by chunk content hash |
| Indexing | `src/repositories/qdrant_repo.py` | Named `dense` + `sparse` vectors; payload carries tenant, workspace, document, version, ACL from the first ingest |

`ComplexPDFParser` (`src/parsing/pipeline.py`) runs the parsing stages;
`IngestionPipeline` (`src/ingestion/pipeline.py`) adds embedding and indexing.

### Answering a question

1. **Retrieve** (`src/retrieval/service.py`): one Qdrant query fuses the dense
   and sparse candidate lists with Reciprocal Rank Fusion, always under the
   caller's tenant filter.
2. **Rerank**: the cross-encoder reads question and chunk together and reorders
   the top `RERANK_TOP_N` (50).
3. **Abstain?** If the top rerank score is below `ABSTAIN_THRESHOLD` (0.39,
   calibrated — see [Abstention](#abstention)), refuse without calling the model.
4. **Build context** (`src/generation/context_builder.py`): the top
   `CONTEXT_TOP_K` (6) chunks become numbered sources `[1]…[n]`, with a slot made
   for a figure ranked just below the cut (`FIGURE_SLOT_WINDOW`); table chunks are
   hydrated to the full table; figure chunks carry the rendered figure itself.
5. **Generate** (`src/generation/service.py`) with a system prompt that requires
   a citation on every factual claim and a refusal when the sources are silent.
6. **Verify** (`src/generation/citations.py`): every `[n]` must point at a source
   the model actually received; citation coverage is the share of factual
   sentences that cite one.

---

## Corpus

Two recent public NASA–SpaceX Space Act Agreements, both born-digital, stored in
`data/`. `IngestionPipeline.ingest_directory("data")` ingests every PDF there with
`document_id` = file name (without `.pdf`).

| | CSP (2022) | CCSC2 (2023) |
|---|---|---|
| File | `NASA_SpaceX_CSP_Space_Act_Agreement_2022.pdf` | `NASA_SpaceX_CCSC2_Space_Act_Agreement_2023.pdf` |
| Agreement | Funded SAA — Communications Services Project (optical data relay over Starlink laser links). Signed 15 Apr / 31 May 2022 | Unfunded SAA-UA-23-38918 — Collaborations for Commercial Space Capabilities 2 (Starship LEO architecture). Signed 31 May / 13 June 2023 |
| Pages | 38 | 24 |
| Tables | Appendix B: 14 milestones with amount and due date, one table per page (pp. 29–38); **$69,955,973** in total | Article 4: 13 Starship milestones with target quarters, split over pp. 3–5 |
| Parse (measured) | 189 chunks, OCR 0/38, 10 tables, 1 tiny image filtered, 1.5s | 120 chunks, OCR 0/24, 3 tables, 0.6s |

**Why these two.** They share most of their boilerplate (authority, liability
cross-waiver, IP and data rights, termination, disputes), so the right clause
usually exists in both and only the document makes an answer correct. That makes
retrieval meaningfully harder than on one contract, and it is where reranking
earns its cost.

**OCR runs on 0 of 62 pages, by design.** Both files are digital: the text layer
*is* the source text, so Tesseract could only reproduce it or add errors. The
scan path (re-OCR a scanned page and keep the better reading) was measured on the
2006 COTS agreement this corpus replaced — see
[Earlier measurements](#earlier-measurements) — and is covered by
`tests/test_ocr_gate.py` with synthetic scans.

**Tables are headerless.** Both milestone schedules start with Milestone 1, not a
header row. A first row with multi-line or long (> 60 character) cells stays data
instead of becoming column names.

---

## Results

Retrieval-only, 60 golden questions (52 answerable), measured on this corpus.
Relevance is judged by document + page.

| Config | Recall@5 | Recall@20 | nDCG@5 | MRR | Hit@1 | p50 latency |
|---|---|---|---|---|---|---|
| Hybrid (dense + sparse, RRF) | 0.846 | 0.958 | 0.763 | 0.780 | 0.673 | ~11 ms |
| Hybrid + rerank | **0.925** | **0.988** | **0.902** | **0.927** | **0.885** | ~3.7 s |

| Slice (hybrid + rerank) | Recall@5 | Hit@1 |
|---|---|---|
| CSP questions | 0.902 | 0.846 |
| CCSC2 questions | 0.949 | 0.923 |
| Table questions (13) | 0.855 | 0.692 |
| Text questions | 0.949 | 0.949 |

- **Reranking is worth +0.08 Recall@5 and +0.21 Hit@1**, mostly by separating
  the two contracts' shared boilerplate. It costs ~3.7 s per query on a laptop
  CPU; `RERANK_TOP_N` is the knob.
- **The one miss with reranking is `eval_009`**: "Which CSP milestone carries the
  largest payment?" Answering means comparing amounts across ten table pages,
  which page-level retrieval cannot do. That is the case for a SQL table store
  (Phase 6).
- **Generation metrics on this corpus are not measured yet.** A full run with an
  LLM (`evaluation.runner run` without `--retrieval-only`) is what produces
  citation coverage and the model's own refusals; see [Evaluation](#evaluation).

### Abstention

`RetrievalService` refuses without calling the LLM when the top rerank score is
below `ABSTAIN_THRESHOLD`. The threshold is **calibrated on all 60 golden
questions** (`python -m evaluation.runner calibrate`, notebook §11), not guessed.

| Group | Top rerank score |
|---|---|
Scores are the cross-encoder's probability that the passage answers the question
(0–1).

| Group | Top rerank score |
|---|---|
| Unanswerable (8) | 0.324 · 0.514 · 0.586 · 0.646 · 0.756 · 0.906 · 0.967 · 0.986 |
| Answerable, evidence retrieved (51) | 0.466 – 0.99 (43 of them ≥ 0.9; the two lowest are table questions) |
| Answerable, evidence not retrieved (1) | 0.267 (`eval_009`) |

The score separates the groups only moderately (AUC 0.84). Thresholds compared:

| Threshold | Unanswerable caught | Answerable refused | …with evidence in context |
|---|---|---|---|
| **0.39 (current)** | **1 / 8** | **1** | **0** |
| 0.50 | 1 / 8 | 3 | 2 |
| 0.60 | 3 / 8 | 3 | 2 |
| 0.80 | 5 / 8 | 3 | 2 |
| 0.90 | 5 / 8 | 9 | 8 |

**Rule:** the highest threshold that never refuses an answerable question whose
evidence reached the model's context. Abstention runs before generation, so a
false refusal there discards evidence the model already had. At 0.39 the
off-topic arbitration question is refused, and so is `eval_009`, whose evidence
retrieval never finds. Retrieval-only eval: correct abstention 0.125, missed-answer
rate 0.019, retrieval metrics unchanged.

**What it cannot do:** the three trap questions (a per-gigabyte price, a Gbps data
rate, an empty Appendix 2) score 0.91–0.99, as high as real answers, because the
sources discuss exactly those topics. The reranker measures topical relevance, not whether
the answer is present; those refusals are the model's job (system prompt + citation
check), and measuring them needs a run with generation.

Recalibrate whenever the corpus, the reranker or `CONTEXT_TOP_K` changes.

**Scores used to be squashed.** Until the reranker was fixed, `CrossEncoder.predict`
(which already applies the model's sigmoid) was followed by a second sigmoid, so
every score fell between ~0.50 and 0.73 (an unrelated pair: 0.000016 → 0.500004)
and the threshold was 0.60. The reranker now asks for raw logits and applies one
sigmoid; ranking and refusal decisions are identical, only the scale changed.

---

## Quickstart

Two ways to run: **locally without Docker** (parsing, notebook, evaluation; no
API) or the **Docker stack** (API, worker, Qdrant, Redis, MinIO).

### Prerequisites

- Python **3.12** (on Apple Silicon, a native arm64 build — see Troubleshooting)
- [`uv`](https://docs.astral.sh/uv/) (or pip)
- Tesseract: `brew install tesseract` (macOS) / `apt-get install tesseract-ocr`.
  Required: the parser checks for it at startup, even though it only runs on
  scanned pages.
- Docker with Compose v2, for the stack

### Local, without Docker

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

`requirements.txt` is the core. Some features need extras that are deliberately
kept out of it:

| Extra | Needed for | Install |
|---|---|---|
| `sentence-transformers` (pulls torch, ~2 GB) | Cross-encoder reranking. Without it, retrieval silently falls back to fused order and abstention cannot fire | `uv pip install sentence-transformers` |
| `boto3` | Bedrock generation, S3/MinIO storage | `uv pip install boto3` |
| `anthropic` / `openai` | The non-Bedrock providers | `uv pip install anthropic` |
| `ipykernel`, `matplotlib` | The walkthrough notebook | `uv pip install ipykernel matplotlib` |
| `celery`, `redis` | Running a worker outside Docker | `uv pip install celery redis` |

Configure and check:

```bash
cp .env.example .env
echo "TESSERACT_CMD=$(which tesseract)" >> .env    # optional: otherwise resolved from PATH
python config/settings.py                          # prints resolved settings, then "Config OK."
```

Ingest both contracts into a local Qdrant directory and ask three questions:

```bash
python run_demo.py
```

`run_demo.py` writes the index to `./data/qdrant` (embedded Qdrant, no server).
The LLM provider follows `LLM_PROVIDER`; when it is empty, Bedrock is
auto-detected if boto3 is installed and **any** AWS credentials resolve
(including a `~/.aws` profile), which makes paid calls. With no provider
available it falls back to the offline echo stub, which returns the top source
verbatim — enough to check retrieval and citations at no cost.

### Docker stack

```bash
cp .env.example .env            # then fill in the values below
docker compose -f docker/docker-compose.yml --env-file .env up -d --build
curl localhost:8000/ready
```

`--env-file .env` is not optional: Compose resolves a bare `.env` relative to the
compose file, so without the flag it reads `docker/.env` and ignores the
project-root file.

Values to set in `.env` for the stack:

```bash
# Object storage (MinIO in compose)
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
```

- MinIO credentials are separate from AWS ones on purpose. In AWS, both the
  bucket and Bedrock are reached through the task role, so `S3_ACCESS_KEY_ID` is
  left unset and boto3's default credential chain resolves both.
- `BEDROCK_MODEL_ID` needs the `global.` (or `us.` / `eu.`) prefix: newer Claude
  models are served through cross-region inference profiles and the bare model id
  does not resolve.
- Leave `GENERATION_MODEL` unset with Bedrock — it takes precedence over
  `BEDROCK_MODEL_ID`.
- **The images do not install `sentence-transformers`**, so the stack runs
  without reranking (`/ready` reports `"reranker": "none"`). See Known issues.

Then upload both contracts:

```bash
for f in data/*.pdf; do curl -s -F "file=@$f" localhost:8000/v1/documents; echo; done
```

---

## Using the API

Interactive docs at `http://localhost:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/documents` | Multipart upload. Stores the PDF, queues ingestion, returns `202` with a `job_id` |
| `POST` | `/v1/documents/upload-url` | Presigned PUT URL, so large files never pass through the API |
| `POST` | `/v1/documents/commit` | Queue ingestion of an object uploaded via the presigned URL. Rejects keys outside the caller's tenant prefix |
| `GET` | `/v1/documents/jobs/{job_id}` | Ingestion job status |
| `GET` | `/v1/documents` | Indexed chunk count for the caller's scope |
| `POST` | `/v1/chat` | Ask: answer, citations, coverage, latencies, token counts |
| `POST` | `/v1/chat/stream` | Same, streamed with stage progress (SSE) |
| `POST` | `/v1/chat/search` | Retrieval only, no LLM call |
| `GET` | `/health` | Liveness: answers whenever the process is up |
| `GET` | `/ready` | Readiness: Qdrant reachable; reports the active embedder, reranker and generator |

Chat request body:

```json
{"question": "How much is CSP Milestone 1 worth?", "top_k": 6, "include_images": true,
 "document_ids": ["NASA_SpaceX_CSP_Space_Act_Agreement_2022"]}
```

Only `question` is required. `document_ids` restricts retrieval to those
documents.

**Auth.** With `ENVIRONMENT=local`, requests without an `Authorization` header run
as the default tenant. In any other environment a `Bearer` token is required, but
it is **not yet verified** (Phase 4) — do not expose a non-local deployment.

### `ask.sh`

```bash
./ask.sh "Under the CSP agreement, how long does NASA have to accept a milestone?"
./ask.sh                      # no arguments: runs five demo questions, one unanswerable
```

Prints the answer with inline `[n]` markers, each source's page, section and
score, then citation coverage, grounding, retrieval and generation latency, and
token counts. Needs the stack running with both documents ingested.

---

## The walkthrough notebook

`notebooks/01_pipeline_walkthrough.ipynb` runs the real code in `src/` one stage
at a time on both contracts, with tables and plots of what each stage produces.
It needs no Docker: Qdrant runs in memory and artifacts go to
`notebooks/_output/` (git-ignored).

| § | Shows |
|---|---|
| 1 | The PDFs: digital vs scanned, page images |
| 2 | The OCR gate, and what Tesseract would have produced on a digital page |
| 3 | The full parse of both documents |
| 4–5 | Images, and the milestone tables (summing CSP amounts from table cells) |
| 6–7 | Chunks with their contextual prefix; dense + sparse embeddings |
| 8–9 | Indexing with tenant payloads; tenant isolation (a search without a tenant filter raises) |
| 10–11 | Dense vs hybrid vs reranked retrieval on a table question; abstention scores |
| 12 | The exact prompt the model receives, and offline answers |
| 13 | The 60-question eval, per document and per content type |
| 14 | Which modules are implemented vs placeholders |

**Kernel.** Use the project's `.venv`. Register it once:

```bash
uv pip install ipykernel matplotlib
python -m ipykernel install --user --name multimodal-rag \
  --display-name "Multimodal RAG (.venv)" --env PYTHONPATH "$PWD"
```

Then pick **Multimodal RAG (.venv)** as the kernel. The setup cell prints the
interpreter path and warns if required packages are missing.

Knobs at the top: `USE_RERANKER` (first run downloads ~2 GB), `USE_LLM` (one real
LLM call, ~$0.006), `RUN_FULL_EVAL` (free, ~2 minutes with reranking).

---

## Evaluation

### The golden set

`evaluation/golden_set.jsonl`, one JSON object per line:

```json
{"id": "eval_008", "question": "How much is CSP Milestone 1 (Kickoff/Concept Overview) worth, and when is it due?",
 "expected_source": {"document_id": "NASA_SpaceX_CSP_Space_Act_Agreement_2022", "page_no": 29, "pages": [], "chunk_ids": []},
 "expected_answer": "$686,000, due award date + 2 months", "answer_type": "extractive",
 "content_type": "table", "difficulty": "easy", "unanswerable": false,
 "notes": "Evidence: \"Amount: $686,000\""}
```

- **60 questions**: `eval_001`–`030` CSP, `eval_031`–`060` CCSC2. 52 answerable,
  8 unanswerable; 13 answered from tables; 16 easy, 29 medium, 15 hard.
- **Phrased as a user would ask**, and every question names its agreement (or
  says "either agreement"), so none is ambiguous across the two contracts.
- **Verifiable**: each CSP item's `notes` holds a verbatim evidence quote, checked
  by script against its page.
- **Unanswerables include traps**: a per-gigabyte price the CSP agreement only
  ever calls "drafted"; a milestone *payment* under the unfunded CCSC2; an
  Appendix 2 that is a heading with no body. A system that pattern-matches
  "payment" or "Appendix 2" will answer them anyway.
- **No personal data**: the points-of-contact articles name people with emails
  and phone numbers (public record); no question asks for them.

Relevance is judged by **document + page**, not chunk id, so the set survives
chunking changes. Each relevant page is credited once.

### Metrics

| Metric | Meaning |
|---|---|
| Recall@k | Share of relevant pages found in the top k |
| nDCG@5 | Ranking quality of the top 5, relevant pages credited once |
| MRR | 1 / rank of the first relevant hit |
| Hit@1 | Top result is relevant |
| Correct abstention | Unanswerable questions the system refused. Retrieval-only runs count the threshold only; model refusals need generation |
| False-answer rate | Unanswerable questions it answered anyway (same caveat) |
| Missed-answer rate | Answerable questions it refused |
| Citation coverage | Share of factual answer sentences carrying a valid citation (needs generation) |

### Running it

`run` evaluates against an existing index, so ingest first (e.g. `python
run_demo.py`, which writes `./data/qdrant`):

```bash
# retrieval only, free
python -m evaluation.runner run --config-id hybrid --qdrant-path ./data/qdrant --retrieval-only --no-rerank
python -m evaluation.runner run --config-id hybrid_rerank --qdrant-path ./data/qdrant --retrieval-only

# full run with generation: ~60 LLM calls, roughly $0.35 on Bedrock Sonnet
python -m evaluation.runner run --config-id bedrock_full --qdrant-path ./data/qdrant

# compare saved runs
python -m evaluation.runner compare evaluation/results/hybrid_*.json evaluation/results/hybrid_rerank_*.json

# recompute ABSTAIN_THRESHOLD from the golden set (needs sentence-transformers, ~4 min)
python -m evaluation.runner calibrate --qdrant-path ./data/qdrant
```

`calibrate` prints the score distribution, AUC, a threshold sweep and the
suggested value, and saves the per-question scores to `evaluation/results/`.

Omit `--qdrant-path` to evaluate against the Qdrant server at `QDRANT_URL` (the
Docker stack). Results are written to `evaluation/results/` (git-ignored) with
the config and the golden set's content hash, so runs on different golden-set
versions are never compared silently.

`python -m evaluation.runner bootstrap` drafts questions from parsed chunks for a
**new** corpus. With `--force` it overwrites `golden_set.jsonl` — do not run it on
this corpus.

---

## Configuration reference

Settings are read from the environment and `.env` (`config/settings.py`,
validated at import). Run `python config/settings.py` to print what resolved.

| Variable | Default | Purpose |
|---|---|---|
| `ENVIRONMENT` | `local` | `local` / `dev` / `staging` / `prod`. `local` enables the auth bypass and readable logs |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `OUTPUT_DIR` | `data/parsed_pdf_output` | Where parse debug artifacts are written |
| `TESSERACT_CMD` | from `PATH` | Tesseract binary |
| `OCR_MIN_CHARS` | `100` | OCR a page with fewer selectable characters, unless that short text has real words (a figure caption). `0` forces OCR everywhere |
| `OCR_SCAN_COVERAGE` | `0.85` | A page whose largest image covers this share is a scan and is re-OCR'd. `> 1` disables |
| `OCR_QUALITY_MARGIN` | `0.05` | On a scan, Tesseract replaces the text layer unless it scores this much lower |
| `OCR_LANGUAGE` / `OCR_TIMEOUT_SECONDS` | `eng` / `90` | Tesseract language; per-page timeout |
| `RENDER_SCALE` / `RENDER_FORMAT` | `2.0` / `webp` | Page render for OCR (2.0 ≈ 144 DPI) |
| `MIN_IMAGE_PIXELS` / `MAX_IMAGE_ASPECT_RATIO` | `100` / `10.0` | Images smaller or thinner than this are filtered as noise |
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_RATIO` | `512` / `0.15` | Chunk budget and overlap |
| `QDRANT_URL` / `QDRANT_API_KEY` / `QDRANT_COLLECTION` | `http://localhost:6333` / — / `chunks` | Vector store |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense model (384-dim). Changing it changes the vector width: recreate the collection |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder (needs `sentence-transformers`) |
| `DENSE_TOP_K` / `SPARSE_TOP_K` / `RRF_K` | `100` / `100` / `60` | Candidate lists and fusion constant |
| `RERANK_TOP_N` | `50` | Candidates the cross-encoder reorders; the main latency knob |
| `CONTEXT_TOP_K` | `6` | Sources passed to the model |
| `FIGURE_SLOT_WINDOW` | `10` | If no figure is among the `CONTEXT_TOP_K` sources but one ranks within this many, it replaces the last source so the model gets the image. `0` disables |
| `ABSTAIN_THRESHOLD` | `0.39` | Refuse below this top rerank score. Calibrated with `evaluation.runner calibrate`; recalibrate when the corpus or reranker changes |
| `LLM_PROVIDER` | auto | `bedrock` / `anthropic` / `openai`; auto-detect, else offline echo stub |
| `BEDROCK_MODEL_ID` | `global.anthropic.claude-sonnet-4-6` | Bedrock inference profile |
| `GENERATION_MODEL` / `LLM_API_KEY` | — | Model and key for Anthropic / OpenAI |
| `AWS_REGION` | `us-east-1` | Bedrock and S3 region |
| `S3_BUCKET` / `S3_ENDPOINT_URL` / `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` | `rag-docs` / — / — / — | Object storage; endpoint and keys only for MinIO |
| `REDIS_URL` | — | Celery broker |
| `POSTGRES_DSN` | — | Reserved; compose runs Postgres, but no code uses it yet |

`.env.example` lists them with comments. `.env` is git-ignored and excluded from
Docker builds.

---

## Tests and CI

```bash
pytest -q                                                     # 131 tests, ~1 s, no Tesseract, server or network needed
ruff check . --isolated --select E9,F63,F7,F82                 # the same lint CI runs
```

| File | Covers |
|---|---|
| `tests/test_parsing.py` | Clause-heading detection: real headings vs wrapped lines, OCR noise, sub-item letters |
| `tests/test_outline.py` | Headings from a label's own contents list: hazard ratios, CIs and doses are not headings; front matter labelled `Highlights`; Boxed Warning and Medication Guide named; sections carried across chunks and pages; contracts fall back to the pattern |
| `tests/test_ocr_gate.py` | Scan detection on in-memory PDFs, `text_quality`, text layer vs OCR choice, `effective_text`; short text layers: figure captions kept, blank pages OCR'd (fake OCR engine, no Tesseract) |
| `tests/test_tables.py` | Header promotion vs headerless tables |
| `tests/test_tenant_isolation.py` | Two tenants ingesting the same contract (same `document_id` and `version_id`): both keep their chunks, dense and hybrid search return only the caller's tenant, version flips stay in their tenant, point ids differ across tenants and workspaces, a missing tenant raises. Runs on an in-memory Qdrant |
| `tests/test_calibration.py` | Threshold selection rule, sweep and AUC on synthetic scores |
| `tests/test_figures.py` | Figure captions (above, previous page, a neighbour's caption below, continued, none), region vs whole-bitmap rendering, image chunks (caption, OCR, `image_uri`, section), figure slot |
| `tests/test_generation.py` | Citations cover only sources sent to the model: when the context budget drops a source, its marker is invalid, it is not listed under the answer (cited, uncited or failed generation), and the drop is reported as degraded |
| `tests/test_ingestion.py` | Dedupe by file content: identical bytes skipped before parsing (also under a new name); an amended file under the same name re-indexed and its old chunks removed; legacy chunks without a hash replaced; dedupe and cleanup stay inside their tenant and workspace. Fake parser and embedder, in-memory Qdrant |

`.github/workflows/ci.yml` runs on every pull request and every push to `main`:
Python 3.12, `pip install -r requirements.txt`, ruff (crash-class rules only —
the full rule set has a backlog of style findings), then pytest.

`test_retrieval.py` exists with a docstring only; a reranked-retrieval test is
the next to write.

---

## Adding your own documents

1. Put PDFs in `data/`. The file name (without `.pdf`) becomes the `document_id`.
2. Ingest: `python run_demo.py` (local, `./data/qdrant`) or upload through the
   API.
3. Scanned PDFs work: pages are detected as scans and OCR'd automatically.
   Install Tesseract first.
4. To evaluate, add questions to `evaluation/golden_set.jsonl` with
   `expected_source.document_id` set to the new file name, and name the document
   in each question when another document could answer it too.
5. **Updating a document**: ingest the new file under the same file name. It is
   re-indexed and its old chunks are removed. Re-ingesting an unchanged file is a
   no-op (`DEDUPLICATED`, nothing parsed), even under a different file name.
6. **Removing a document**: deletion is not automatic. Delete `data/qdrant` (or
   the collection) and re-ingest the rest, or call
   `QdrantRepository.delete_document(tenant_id, document_id)`.

---

## Design decisions

**Tenancy is in the payload before auth exists.** Every point carries
`tenant_id`, `workspace_id`, `version_id`, `acl_principals` and `effective_from`
from the first ingest. Adding those fields after 100k documents means a full
re-index; adding them now costs nothing.

**Authorization is structural, not procedural.** `QdrantRepository` is the only
module allowed to hold a Qdrant client. Every filter is built inside it from a
`UserContext`, and a search without a `tenant_id` clause raises
`TenantFilterMissing`. In RAG an isolation bug does not error — it returns a
fluent answer built from another tenant's contracts — so the check has to be
loud. `/v1/documents/commit` re-derives the tenant prefix from the caller's
context and rejects a `source_uri` outside it.

**Object storage, not local disk.** API and worker are separate tasks on
separate hosts, so a file on local disk is invisible to the process that parses
it. Keys are content-addressed as `{tenant_id}/originals/{sha256}.pdf`, so an
identical re-upload is stored once.

**Ingestion dedupes on file content, not file name.** The pipeline hashes the
file first (milliseconds) and looks for a current chunk with that
`content_sha256` in the same tenant and workspace. If one exists the job is
`DEDUPLICATED`: no parse, no OCR, no embedding, even if the file arrived under a
new name. Matching on content is what lets an amended contract saved under the
same file name through: it is re-indexed, then that document's chunks from any
other file hash are deleted. New chunks are written before old ones are removed,
so the document is never missing from search. The scope matters: a file indexed
in another workspace is invisible to this one, so it is indexed again there.

**Point ids are per tenant and workspace.** A point's id is a UUID derived from
`tenant_id | workspace_id | version_id | page | chunk_no`, so re-ingesting a
document upserts in place (retries are safe) while the same contract in two
tenants, or two workspaces, never collides. `version_id` comes from the file name
and content hash, so it is *not* unique across scopes; ids built from it alone let
a second upload overwrite the first scope's points and re-stamp them as its own.
The same rule applies to `set_version_current` and `delete_stale_versions`, which
only touch points inside the caller's scope.

**Hybrid retrieval is wired from the first ingest.** The collection is created
with named `dense` and `sparse` vectors because Qdrant cannot add a named vector
to existing points.

**The repository refuses a dimension mismatch.** Writing 384-dim vectors into a
1024-dim collection fails in ways that look like bad retrieval, not bad config.
`ensure_collection` compares widths and raises with both numbers.

**Section headings come from the document's own contents.** In FDA labels a
section-shaped number at the start of a line is often data: `0.69 (0.52, 0.90)` is
a hazard ratio, `5.1 (4.9, 6.0)` a median with its CI, `2.5 mg, yellow, round` a
tablet. Labels list their real sections under "FULL PRESCRIBING INFORMATION:
CONTENTS", so a line is a heading only if its number is listed and its text starts
like the listed title (`src/parsing/outline.py`). Front matter (Highlights and the
contents, which repeat every heading) is labelled `Highlights` and not split; the
boxed warning, Medication Guide and Instructions for Use get their own names. Every
other chunk inherits the section in force, across page breaks, so a citation
always names a section. On the three test labels this found every listed section
(53/53, 68/68, 77/77), produced none that is not listed, and cut chunks without a
section from about 30% to one per label (the bare "FULL PRESCRIBING INFORMATION"
title line).

**A short text layer is not an empty one.** On a figure page the text layer is
often just the caption (`Figure 21: Kaplan-Meier Curve for Overall Survival in
KEYNOTE-B15`, 65 characters). Replacing every layer under `OCR_MIN_CHARS` with OCR
swapped that caption, the only text saying what the figure is, for Tesseract's
reading of the plot (`tt 1 HIRE t itl HOHE HAY…`); on Keytruda that hit 9 pages.
OCR now replaces a short layer only when it has fewer than three real words (blank
pages, a page number, "Page 3 of 40"), so the caption becomes its own chunk in the
right section and blank carton pages are still OCR'd. The figure itself is the
image path's job.

**One text source per page.** A page's text is either its text layer or OCR
(`PageRecord.text_source`), never both concatenated — that puts near-duplicate
content into one embedding and dilutes it.

**OCR on scans, not on digital pages.** A length-only gate trusts any text layer,
including a scanner's noisy one. A coverage-only gate would OCR digital pages for
nothing. Combining "is this page a scan?" with a quality comparison handles both.
`text_quality` measures token *shape* (letters mixed with digits, `_`,
capital-I-for-l), not faithfulness, so it is only used to choose between two
readings of a scanned page — never to second-guess a digital text layer.

**Headers must look like labels.** pdfplumber returns grids, not semantics. Row 0
becomes column names only when it has no blanks, no duplicates and short
single-line cells; otherwise every row stays data with positional column names,
so nothing is lost to a bad guess.

**Retrieve on text, generate on pixels.** Image chunks are retrieved through
their caption and OCR text, but the image bytes go to the multimodal model at
answer time. The Bedrock Converse API takes raw bytes, not the base64 the
Anthropic Messages API expects.

**A figure is what the document numbers.** In FDA labels, Kaplan-Meier curves
and drug-interaction forest plots hold results the text does not repeat (a
curve's "Number at risk" row, a forest plot's fold changes), while chemical
structures, carton art and Instructions-for-Use drawings have no "Figure N:"
caption. So only captioned images become image chunks: Keytruda 52/52 numbered
figures, Xarelto 12/12, Eliquis 5/5, nothing else. A caption is looked for above
the figure, then at the bottom of the previous page (figures pushed over a page
break), and only then below it: checking "below" first gave 10 of Keytruda's 52
figures their neighbour's caption. The figure is rendered from the page region
(keeping axis text drawn on top), or from the whole bitmap when one image is
placed across a page break (Xarelto Figure 3). The chunk's text is the caption
plus the figure's OCR text, which adds the terms people search with ("Number at
Risk", arm names, the interacting drugs); its section is the section where the
caption is printed.

**A figure slot in the context.** A figure chunk is short and its OCR noisy, so
the cross-encoder can rank it a few places below text chunks on the same topic
even when only the figure holds the answer. If no figure is among the
`CONTEXT_TOP_K` sources but one ranks within `FIGURE_SLOT_WINDOW`, it replaces
the last source. Measured: "In KEYNOTE-B15, how many patients in the
perioperative KEYTRUDA + EV arm were still at risk at 24 months?" ranks Figure 21
10th; with the slot the model receives the curve and answers **325**, read from
the figure, citing it.

**Images dedupe on content hash, not xref.** The same logo has a different xref
on every page, so xref-keyed dedupe extracts it once per page.

**`/ready` treats a missing collection as ready.** The collection does not exist
until the first ingest, and the first ingest arrives through the load balancer —
failing readiness on "not found" would keep a fresh deployment out forever.

**Celery favours correctness over throughput.** `task_acks_late` with
`task_reject_on_worker_lost`, so a document whose worker dies is redelivered, not
lost; `worker_prefetch_multiplier=1`, so a long parse doesn't hold short jobs
hostage; `worker_max_tasks_per_child=50`, because PyMuPDF and the models leak.

**Evaluation matches on page, not chunk id.** Chunk ids change with every
chunking config, which would make the golden set useless for exactly the
comparisons it exists for. Each relevant page is credited once — crediting it
per matching chunk produced nDCG above 1.0.

**Only sources the model received are citable.** The context builder has a
24,000-character text budget and stops adding sources when it runs out, so with
long hydrated tables the last of the `CONTEXT_TOP_K` sources can be dropped.
Citations are built from the markers actually sent, not from what retrieval
returned: a `[n]` pointing at a dropped source is reported as invalid, a dropped
source is never listed under the answer, and the answer's `degraded` list names
what was dropped (`sources_dropped_from_context` in the logs).

**A cited sentence is never tested for refusal wording.** Coverage used to drop
any sentence matching a refusal pattern, including "…per clause 11.4 [1], but no
clause specifies X", scoring a fully grounded answer 0.00. Coverage over zero
factual sentences is 1.0: a correct abstention is not an ungrounded answer.

**Embeddings are cached by chunk text.** An identical chunk (same text, including
its document/page prefix) is embedded once per process: re-embedding a document,
or ingesting the same file for a second tenant, reuses the vectors (50% hit rate
measured in that case). Similar clauses in *different* contracts are not shared:
the prefix and small wording differences ("Participant" vs "Partner") make their
text differ. The cache is in memory, so it resets with the process.

---

## Known issues

**Abstention only catches off-topic questions.** The calibrated threshold (0.39)
refuses 1 of 8 unanswerable questions without refusing any answerable one whose
evidence was retrieved; the rest, including all three traps, score like real
answers and reach the model. See [Abstention](#abstention). Measuring the model's
own refusals needs a run with generation, not yet done on this corpus.

**The Docker images run without reranking.** Neither Dockerfile installs
`sentence-transformers`, and `build_reranker` falls back to a no-op with a
warning. The stack therefore serves fused order (the "Hybrid" row in
[Results](#results)) and never abstains. Adding it pulls torch (~2 GB) into the
image.

**Authentication is a placeholder.** Outside `ENVIRONMENT=local`, any bearer
token is accepted without verification and mapped to the default tenant.
Tenant isolation is enforced in the repository, but nothing yet establishes who
the caller is.

**Contracts can still get false section headings.** Documents with a contents
list (FDA labels) only accept listed headings. Without one, the clause pattern is
used, and a line starting with a number and a period — a numbered list item
(`1. Provide NASA with data…`) or a wrapped reference (`3.3 of AFP) that…`) — is
still read as a heading. It affects section labels and chunk boundaries, not which
text is indexed.

**Text can come out of a page in the wrong order.** PyMuPDF returns text in the
file's internal order, which is usually reading order but not always: on Eliquis
p. 9 the three headings `3`, `4`, `5` come first and the bullet text under `3`
comes after `5`, so the tablet strengths are labelled § 5. Position-sorted
extraction (`get_text(sort=True)`) fixes that page; it is not enabled yet because
it changes the text of every page of every document and needs its own evaluation.

**Comparisons across tables are out of reach.** "Which milestone pays the most?"
needs all ten CSP table pages at once; page-level retrieval returns some of them.
This is `eval_009`, the only miss with reranking.

**Figure images are local files.** `image_uri` is a path under `OUTPUT_DIR` on the
machine that parsed the document. In one process (local runs, the notebook) the
model gets the figure; with separate API and worker containers the API cannot
read the worker's files, so the figure is reported unavailable (`degraded`) and
only its caption and OCR text are used. Uploading figures to object storage
alongside the PDF fixes that.

**Hydrated tables crowd out sources.** Table chunks are retrieved by a compact
summary but sent to the model as the full table, and the CSP milestone tables run
to thousands of characters each. On table-heavy questions the 24,000-character
budget fills after about five sources and the rest are dropped (reported as
`degraded`, never cited). Sending only the relevant rows would fix the cause.

**Compose hard-codes `EMBEDDING_MODEL`.** It is a literal in
`docker/docker-compose.yml`, not `${EMBEDDING_MODEL}`, so changing `.env` has no
effect on the stack. Edit the literal (and recreate the collection).

---

## Troubleshooting

**Notebook: everything shows `MISSING` / `No module named 'pandas'`.** The
notebook is on another project's kernel. Select **Multimodal RAG (.venv)** (see
[the notebook section](#the-walkthrough-notebook) to register it).

**Notebook: `ImportError: cannot import name …` right after `git pull`.** The
running kernel still holds the old modules. Restart the kernel, then run all
cells from the top.

**Old answers or a dimension error after changing documents or models.** The
index still holds the old chunks or vector width. Delete `data/qdrant` (local) or
the collection (server) and re-ingest.

**Duplicate results after upgrading past the point id changes.** Point ids now
include tenant and workspace, and chunks carry a `content_sha256`. An index built
before these changes uses the old ids, so recreate the collection (or delete
`data/qdrant`) and re-ingest once.

**Docker: settings from `.env` are ignored.** Pass `--env-file .env`; Compose
otherwise reads `docker/.env`.

**Docker: a bind mount created a directory named `~`.** Compose does not expand
`~` in volume paths; use an absolute path.

**Docker: permission denied writing logs or output.** Containers run as uid
1001. Scratch output goes to `/tmp/work`; an unwritable log directory degrades to
console logging.

**Bedrock: model not found / on-demand throughput error.** Use the inference
profile id with its prefix (`global.anthropic…`), and leave `GENERATION_MODEL`
unset. `aws bedrock list-inference-profiles --region us-east-1` lists what your
account can reach.

**Apple Silicon: `cryptography` fails to build.** The interpreter is x86_64 under
Rosetta:

```bash
python -c "import platform; print(platform.machine())"   # want arm64
uv python install cpython-3.12-macos-aarch64              # if it says x86_64
```

---

## Project layout

```
config/            settings.py — env-driven settings, validated at import
src/
  core/            models.py (typed domain objects) · context.py (tenancy: UserContext, IngestContext)
  parsing/         page_text · ocr · images · tables · chunker · pipeline (ComplexPDFParser)
  ingestion/       embedder (fastembed, cached) · pipeline (parse → embed → index)
  repositories/    qdrant_repo (the only Qdrant client) · object_store (S3 / MinIO)
  retrieval/       service — hybrid search, RRF, rerank, abstention
  generation/      service (Bedrock / Anthropic / OpenAI / echo) · context_builder · citations
  workers/         app.py — Celery app and the ingest.document task
  api/             main.py (app, /health, /ready) · deps.py (auth context) · routers/ (documents, chat)
  enrichment/ observability/ security/   placeholders for later phases (one-line modules)
evaluation/        metrics · runner (CLI) · golden_set.jsonl · results/ (git-ignored)
notebooks/         01_pipeline_walkthrough.ipynb · _output/ (git-ignored)
tests/             pytest suite
data/              the two corpus PDFs; local Qdrant and parse output land here (git-ignored)
docker/            Dockerfile.api · Dockerfile.worker · docker-compose.yml
.github/workflows/ ci.yml — ruff + pytest
logger/            structured logging, configured once per process
exception/         pipeline exception carrying stage context
apps/              streamlit_admin (placeholder)
alembic/ prompt_library/   reserved for Phase 2 schema and prompt versions (empty)
run_demo.py        ingest data/ locally and ask three questions
ask.sh             CLI against the API: question in, cited answer and metrics out
template.py        the scaffold script that created the folder structure
```

Notebook §14 lists every placeholder module and its planned purpose.

---

## Roadmap

| Phase | Scope | State |
|---|---|---|
| 1.5 | Backend extraction, conditional OCR, typed models | ✅ |
| 2 | Identity, workspaces, document ownership (Postgres) | partial |
| 3 | Async ingestion: queue, worker, object storage | ✅ |
| 3.5 | Evaluation harness and recorded baseline | ✅ |
| 4 | Token verification, RBAC filtering, audit log, tenant leak test in CI | partial (leak tests ✅) |
| 5 | Hybrid + reranking, abstention threshold | ✅ (threshold calibrated) |
| 6 | Vision captions, table intelligence (SQL over tables), bbox citations | partial |
| 6.5 | Effective-dated versioning, incremental re-ingestion | — |
| 7 | Tracing, dashboards, cost attribution, **eval regression gate** | next (CI for tests ✅) |
| 8 | Production API | ✅ |
| 9 | Connectors, quotas, billing, governance | — |

Evaluation was pulled ahead of the quality phases on purpose: reranking adds
seconds and a GPU to the bill, multimodal enrichment adds a model call per page,
and "probably worth it" is not a number.

The next piece is the **eval regression gate**: run the retrieval-only eval in CI
on every push and fail the build when nDCG@5 or Recall@20 drops past a
tolerance. CI already runs the tests; without the eval in it, the harness is
something you run when you remember to.

There is no frontend phase: the API, `ask.sh`, the notebook and the evaluation
runner are the interface.

---

## Not built, and why

**Eval regression gate** — next (see Roadmap). The CI workflow and the harness
both exist; what remains is running the eval in CI, which needs the embedding
model download cached and a stored baseline to compare against.

**PostgreSQL** — compose runs it, but no code uses it yet. Job records live
behind the job store and document metadata lives in Qdrant payloads, so listing a
tenant's documents queries the vector database and the audit log does not
survive a restart. Needed for identity (Phase 2) and the audit trail (Phase 4);
deferred because it is schema and migrations with no retrieval or generation
gain.

**OpenTelemetry** — deferred. Per-query retrieval and generation timings are
already reported separately, and structlog correlates a request across API and
worker. A collector earns its place when the interesting case is a slow query
that cannot be reproduced.

**RAGAS** — evaluated and declined. Its metrics are LLM-as-judge, which makes
every run slow, costly and nondeterministic — poor properties for something that
should gate a build. The hand-rolled metrics are inspectable, and two real bugs
were found in them (nDCG above 1.0 from double-crediting a page; a correct
abstention scored as ungrounded), which a library treated as an oracle would have
hidden.

---

## Earlier measurements

Kept as a record of the decisions they drove. They were measured on corpora that
are no longer in the repository, so they are not comparable with
[Results](#results).

### 2006 COTS agreement (scanned) — the scan-aware OCR gate

The 2006 NASA–SpaceX COTS agreement is 48 scanned pages with a scanner's text
layer. The original length-only gate trusted that layer on every page.

| | Length-only gate | Scan-aware gate |
|---|---|---|
| Pages OCR'd | 0/48 | 48/48 (Tesseract kept on all 48) |
| Mean `text_quality` (layer → Tesseract) | 0.964 | 0.981 |
| Malformed dollar amounts (`$I0,000,000`, `$12,3`) | 2 | 0 |
| Words per line | 5.3 | 9.2 |
| Parse time | ~36 s | ~36 s (page-scan images no longer OCR'd twice) |
| Retrieval Recall@5, 70 questions, reranked | 0.944 | 0.944 |

Retrieval did not change: dense embeddings already tolerated the noise. The gain
is in the text that generation quotes — exact figures and terms.

### Synthetic 24-page contract — conditional OCR, reranking, embedding size

A synthetic contract (16 tables, 13 images, 89 chunks) with a 39-question
templated golden set.

| | OCR every page | Gated OCR |
|---|---|---|
| Wall clock | 10.4 s | **2.5 s** |
| Pages OCR'd | 24/24 | 0/24 |
| Chunks | 53 | **89** |

Forcing OCR onto pages with a good text layer lost the clause-heading structure
chunking depends on: **OCR-everything is lossier, not just slower.**

| Metric | Dense only | + rerank, bge-large | + rerank, bge-small |
|---|---|---|---|
| Recall@5 | 0.500 | 0.794 | **0.824** |
| nDCG@5 | 0.398 | 0.667 | **0.729** |
| Hit@1 | 0.265 | 0.500 | **0.618** |
| p95 latency | 24 ms | ~2.0 s | ~2.0 s |

Reranking left Recall@20 unchanged (0.853): it fixes *ordering*, not *finding*.
The smaller embedding model won on every metric at a quarter of the vector
width, plausibly because the reranker absorbs the work a stronger first-stage
embedder would do — which is why `bge-small-en-v1.5` is the default.

On that corpus, generation on Bedrock (`claude-sonnet-4-6`) took 0.9–2.8 s and
~$0.006 per query, reconstructed full tables with their footnotes, reported
conflicting definitions instead of averaging them, and refused a question whose
answer was absent rather than assembling one from adjacent text.

---

## Stack

Python 3.12 · FastAPI · Celery · Redis · Qdrant · S3 / MinIO · PyMuPDF ·
Tesseract · pdfplumber · fastembed · sentence-transformers · AWS Bedrock ·
Pydantic · structlog · pytest · ruff · GitHub Actions · Docker Compose

---

## Data sources

Both corpus documents are published by NASA under the NASA Transition
Authorization Act of 2017 (Space Act Agreements must be posted publicly), from
the [NASA Space Act Agreement reading room](https://www.nasa.gov/):

- CSP funded SAA (2022):
  `https://www.nasa.gov/wp-content/uploads/static/saa/domestic/36564_CSP_FSAA_NNC2236564_SpaceX_fully_executed.pdf`
- CCSC2 unfunded SAA (2023):
  `https://www.nasa.gov/wp-content/uploads/static/saa/domestic/38918_SpaceX_CCSC2_SAA-UA-23-38918_Baseline_signed.pdf`

They name NASA and SpaceX personnel with contact details. Those are public
record, but the golden set and the docs deliberately do not use them.
