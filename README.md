# Multimodal RAG over FDA Prescribing Information

Question answering over FDA drug labels for drug-information professionals
(medical information, pharmacists): exact doses, rates and hazard ratios, each
cited to the page, section, table or figure it came from, and a refusal when
the label does not say. It does not give medical advice.

Labels are long PDFs with structure that plain text splitting loses: numbered
sections listed in their own contents, Highlights that summarise every
section, adverse-reaction tables with two-row headers that run over page
breaks, and Kaplan–Meier curves and forest plots whose numbers exist only in
the image. The pipeline parses that structure into a tenant-scoped hybrid
search index; answers are generated on AWS Bedrock (or Anthropic / OpenAI)
with numbered citations that are checked against the sources, and an
evaluation harness measures retrieval, abstention, citations and numeric
exactness on a verified golden set.

The corpus is three labels from DailyMed: Keytruda, Eliquis and Xarelto.

---

## Contents

- [Status](#status)
- [How it works](#how-it-works)
- [Corpus](#corpus)
- [Results](#results)
- [Quickstart](#quickstart)
- [Deploying to AWS](#deploying-to-aws)
- [Using the API](#using-the-api)
- [Notebooks](#notebooks)
- [Evaluation](#evaluation)
- [Configuration reference](#configuration-reference)
- [Tests and CI](#tests-and-ci)
- [Adding labels](#adding-labels)
- [Design decisions](#design-decisions)
- [Known issues](#known-issues)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Roadmap](#roadmap)
- [Not built, and why](#not-built-and-why)
- [Stack](#stack)
- [Data sources](#data-sources)

---

## Status

| Component | State | Notes |
|---|---|---|
| PDF parsing | **Working** | Text layer in reading order, scan-aware OCR, sections from the label's contents, Highlights, multi-page tables, numbered figures |
| Ingestion → Qdrant | **Working** | Dense + sparse named vectors, tenant-scoped payloads, dedupe by file content, embedding cache |
| Tenant isolation | **Enforced, tested** | One repository builds every filter; a search without a tenant filter raises; point ids are per tenant and workspace |
| Retrieval | **Working** | Dense + sparse, RRF fusion, `bge-reranker-v2-m3` cross-encoder, named-section match, figure slot |
| Abstention | **Calibrated** | `ABSTAIN_THRESHOLD` 0.62 on the label golden set; the model refuses most of the rest |
| Generation | **Working** | Bedrock Converse / Anthropic / OpenAI; figures sent as images; citation and refusal checks |
| Evaluation | **Working** | 53-question verified golden set; retrieval, abstention, citation coverage, numeric exactness |
| API, worker, storage | **Working** | FastAPI, Celery, content-addressed S3 / MinIO, Docker Compose |
| UI | **Working** | Streamlit (`apps/ui`): Cognito sign-in, questions, cited answers, sources with their figure images, refusals; an HTTP client of the API |
| Tests + CI | **Working** | 246 pytest tests and a ruff error check on every PR (GitHub Actions) |
| Authentication | **Working** | Amazon Cognito JWTs verified (signature, issuer, expiry, app client); tenant from a token claim; fails closed when unconfigured |
| Containers | **Working** | API image (4.3 GB) carries CPU torch and the reranker; models are baked in and load offline in ~4 s |
| Eval regression gate | **Working** | Every PR: hybrid retrieval on the golden set vs `evaluation/baseline.json`; a drop over 0.02 fails the build |
| AWS deployment | **Deployed, tested** | Terraform (EC2, ECR, S3, Cognito, IAM, CloudWatch); CD from `main` over GitHub OIDC and SSM; figures in S3; sign-in and questions tested end to end |

---

## How it works

```
            ┌──────────┐
            │  Client  │   Streamlit UI · curl · ask.sh · eval runner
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
| Page text | `src/parsing/page_text.py` | PyMuPDF text layer per page, in reading order (`sort=True`) |
| OCR gate | `src/parsing/ocr.py` | Tesseract runs only on a page with no usable text (under `OCR_MIN_CHARS` **and** fewer than three real words) or a scan. A figure page whose layer is just its caption keeps the caption |
| Sections | `src/parsing/outline.py` | Headings come from the label's own "FULL PRESCRIBING INFORMATION: CONTENTS": a line is a heading only if it is listed. The contents list is not chunked; the Highlights are chunked by their own headings |
| Figures | `src/parsing/images.py`, `src/parsing/figures.py` | Images the label numbers ("Figure N:") get their caption and a rendering, and become image chunks (caption + OCR text for retrieval, the image for the model). With `S3_BUCKET` set, the rendering is uploaded to object storage so the API can read it. Structures, carton art and IFU drawings are not figures |
| Tables | `src/parsing/tables.py` | pdfplumber grids → tables: layout boxes dropped, tables joined across page breaks (each row keeps its page), one- and two-row headers read, the printed caption attached |
| Chunking | `src/parsing/chunker.py` | Packs text to `CHUNK_SIZE_TOKENS` within sections; every chunk carries a prefix (label, page, section) and its top-level section title; table row groups cite their own page |
| Embedding | `src/ingestion/embedder.py` | fastembed: dense `bge-small-en-v1.5` (384-dim) + sparse BM25; cached by chunk text |
| Indexing | `src/repositories/qdrant_repo.py` | Named `dense` + `sparse` vectors; payload carries tenant, workspace, document, version, ACL |

`ComplexPDFParser` (`src/parsing/pipeline.py`) runs the parsing stages;
`IngestionPipeline` (`src/ingestion/pipeline.py`) adds embedding and indexing.

### Answering a question

1. **Retrieve** (`src/retrieval/service.py`): one Qdrant query fuses dense and
   sparse candidates with Reciprocal Rank Fusion, under the caller's tenant filter.
2. **Rerank**: the cross-encoder reads question and chunk together and reorders
   the top `RERANK_TOP_N` (20). Chunks from a label section the question names
   exactly ("contraindications", "drug interactions") get a small ordering bonus.
3. **Abstain?** If the best rerank score is below `ABSTAIN_THRESHOLD` (0.62),
   refuse without calling the model.
4. **Build context** (`src/generation/context_builder.py`): the top
   `CONTEXT_TOP_K` (6) chunks become numbered sources `[1]…[n]`, with a slot for
   a figure ranked just below the cut; figure sources carry the image itself.
5. **Generate** (`src/generation/service.py`) under a system prompt that allows
   only the sources, requires a citation on every claim, numbers exactly as
   written with what they apply to, and a refusal when the sources are silent.
6. **Verify** (`src/generation/citations.py`): every `[n]` must point at a source
   the model received; coverage is the share of factual claims that cite one
   (a cited list or table counts once); an answer that claims nothing is a
   refusal and is reported as an abstention.

---

## Corpus

Three US prescribing-information labels from DailyMed, in `data/fda/pdf/`, with
the structured product labeling (SPL) XML they are rendered from in
`data/fda/spl/` as ground truth. `document_id` is the file name (`keytruda`,
`eliquis`, `xarelto`).

| | Keytruda | Eliquis | Xarelto |
|---|---|---|---|
| Drug | pembrolizumab (injection) | apixaban (tablets, oral suspension) | rivaroxaban (tablets, oral suspension) |
| Label version (SPL) | 229, effective 2026-10-16 | 39, effective 2026-08-17 | 65, effective 2026-09-10 |
| Pages | 260 | 72 | 104 |
| Tables (printed captions) | 118 | 19 | 29 |
| Numbered figures | 52 | 5 | 12 |
| Parse (measured) | 754 chunks, 127 tables, 52 figures, 24 s | 198 chunks, 41 tables, 5 figures, 7 s | 279 chunks, 55 tables, 12 figures, 15 s |

**Why these three.** Keytruda is long and table-heavy (adverse reactions per
indication, two-row headers, ~120 tables) with dozens of Kaplan–Meier curves.
Eliquis and Xarelto are both anticoagulants, so they share vocabulary (bleeding,
CrCl, P-gp/CYP3A4, warfarin switching) and only the label makes an answer
correct; they also carry dosing tables, tables split over page breaks, forest
plots and Instructions for Use.

**No OCR is needed.** DailyMed generates the PDFs, so every page has a text
layer; OCR runs on 3 pages, which are blank. The scan path is covered by `tests/test_ocr_gate.py`.

`notebooks/00_fda_data_discovery.ipynb` profiles the corpus: SPL metadata,
document parts, sections, tables and figures, against the SPL counts.

---

## Results

Golden set: 53 questions (45 answerable, 8 unanswerable). Relevance is judged
by label + page. Measured on `main` `cdafa16`, in memory, generation on Bedrock
`claude-sonnet-4-6`.

### Retrieval

| Config | Recall@5 | Recall@20 | nDCG@5 | MRR | Hit@1 | p50 latency |
|---|---|---|---|---|---|---|
| Hybrid (dense + sparse, RRF) | 0.789 | 0.967 | 0.660 | 0.648 | 0.489 | ~30 ms |
| Hybrid + rerank, 20 candidates (default) | **0.933** | **0.967** | **0.826** | **0.801** | **0.667** | ~1.3 s GPU · ~9 s CPU |
| Hybrid + rerank, 50 candidates | 0.944 | 0.967 | 0.832 | 0.808 | 0.667 | ~5 s GPU · ~21 s CPU |

| Slice (hybrid + rerank) | Recall@5 | Hit@1 |
|---|---|---|
| Keytruda (14) | 0.929 | 0.571 |
| Eliquis (16) | 0.969 | 0.688 |
| Xarelto (15) | 0.933 | 0.733 |
| Text questions (31) | 0.919 | 0.710 |
| Table questions (12) | 1.000 | 0.667 |
| Figure questions (2) | 1.000 | 0.000 |

### Answers

| Metric | Value | Meaning |
|---|---|---|
| Numeric exactness | **1.000** | Share of expected doses, rates and ratios the answer states exactly (35 answers) |
| Citation coverage | 0.896 | Share of factual claims carrying a valid citation |
| Correct abstention | 0.875 (7/8) | Unanswerable questions refused (threshold or model) |
| False-answer rate | 0.125 (1/8) | Unanswerable questions answered anyway |
| Missed-answer rate | 0.022 (1/45) | Answerable questions refused |
| Latency p50 / p95 | ~7.5 s / ~16 s | Retrieval + generation with 50 candidates, reranker on the Mac's GPU |

- **Reranking is worth +0.14 Recall@5 and +0.18 Hit@1.** The cross-encoder
  costs ~0.45 s per candidate on a CPU-only server (~0.1 s on an Apple GPU), so
  `RERANK_TOP_N` is the latency knob: 20 candidates keep Hit@1, the abstention
  threshold and the refusals of 50 (Recall@5 0.933 vs 0.944) at 2.5x the speed.
  The answer metrics below were measured with 50.
- **Bedrock's managed rerankers** were measured too: Cohere Rerank 3.5 scored
  better (Hit@1 0.778, 6/8 unanswerable refused by the threshold) in 0.55 s, but
  on-demand use is capped at 3 requests per minute per account, which rules it
  out even for a demo's eval runs.
- **Every expected number was stated exactly** in the 35 answers that had one:
  doses, rates, hazard ratios and their confidence intervals.
- **The missed answer is not a refusal**: the Bedrock call for `keytruda_04`
  failed during the run, and a failed generation is reported as an abstention.
- **One false answer**: `none_08`, a patient-specific question, is declined as
  medical advice but answered with cited label facts (see
  [Known issues](#known-issues)). The model refused the other unanswerable
  questions that got past the threshold. (Answers from that run re-scored with
  the current citation check, which recognises an uncited "The sources cannot
  answer this question" as a refusal.)
- **Hit@1 misses** are mostly answers printed in several places where the
  reranker prefers a neighbouring passage first (Recall@5 is still 0.944). The
  two figure questions rank their figure 2nd and 3rd, behind text that mentions
  it, but the figure is in the context and both answers are right: 145
  ipilimumab patients at risk at 12 months, read from Keytruda Figure 1, and
  rifampin from Eliquis Figure 2.
- **Coverage below 0.8** on ten answers that leave a statement uncited (a
  quoted label sentence, or a list cited only on its closing line).

### Abstention

`RetrievalService` refuses without calling the model when the best rerank score
(the cross-encoder's probability that a passage answers the question) is below
`ABSTAIN_THRESHOLD`. It is calibrated, not guessed (`python -m
evaluation.runner calibrate`, notebook §11): **the highest threshold that never
refuses an answerable question whose evidence reached the model's context**,
because a refusal at this stage discards evidence the model already had.

| Group | Top rerank score |
|---|---|
| Unanswerable (8) | 0.13 · 0.41 · 0.53 · 0.55 · 0.75 · 0.78 · ≥ 0.9 (2) |
| Answerable, evidence retrieved (45) | lowest 0.69 (`eliquis_10`, tablet identification) and 0.81 (`keytruda_12`, contraindications); most above 0.9 |

The score separates the groups well (AUC 0.96). Thresholds compared:

| Threshold | Unanswerable caught | Answerable refused (evidence in context) |
|---|---|---|
| 0.50 | 2 / 8 | 0 |
| 0.55 – 0.65 | 4 / 8 | 0 |
| **0.62 (current)** | **4 / 8** | **0** |
| 0.70 | 4 / 8 | 1 |
| 0.80 | 6 / 8 | 1 |

At 0.62 the threshold refuses grapefruit, the price, the dabigatran comparison
and the reversal agents before the model is called. The other four (a made-up
trial, an indication no label has, heparin-induced thrombocytopenia, a
patient-specific question) score like real answers because the labels discuss
those topics; refusing them is the model's job, and the citation check reports
such a refusal as an abstention.

Recalibrate whenever the corpus, the reranker or `CONTEXT_TOP_K` changes.

---

## Quickstart

Two ways to run: **locally without Docker** (parsing, notebooks, evaluation; no
API) or the **Docker stack** (API, worker, Qdrant, Redis, MinIO).

### Prerequisites

- Python **3.12** (on Apple Silicon, a native arm64 build — see Troubleshooting)
- [`uv`](https://docs.astral.sh/uv/) (or pip)
- Tesseract: `brew install tesseract` (macOS) / `apt-get install tesseract-ocr`.
  Required: the parser checks for it at startup, even though it rarely runs.
- Docker with Compose v2, for the stack

### Local, without Docker

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

`requirements.txt` is the core. Some features need extras kept out of it:

| Extra | Needed for | Install |
|---|---|---|
| `sentence-transformers` (pulls torch, ~2 GB) | Reranking. Without it, retrieval falls back to fused order and abstention cannot fire | `uv pip install sentence-transformers` |
| `boto3` | Bedrock generation, S3/MinIO storage | `uv pip install boto3` |
| `anthropic` / `openai` | The non-Bedrock providers | `uv pip install anthropic` |
| `ipykernel`, `matplotlib` | The notebooks | `uv pip install ipykernel matplotlib` |
| `celery`, `redis` | Running a worker outside Docker | `uv pip install celery redis` |

Configure and check:

```bash
cp .env.example .env
python config/settings.py      # prints resolved settings, then "Config OK."
```

Ingest the three labels into a local Qdrant directory and ask three questions:

```bash
python run_demo.py
```

`run_demo.py` writes the index to `./data/qdrant` (embedded Qdrant, no server).
The LLM provider follows `LLM_PROVIDER`; when it is empty, Bedrock is
auto-detected if boto3 is installed and **any** AWS credentials resolve
(including a `~/.aws` profile), which makes paid calls. With no provider it
falls back to the offline echo stub, which returns the top source verbatim —
enough to check retrieval and citations at no cost.

### Docker stack

```bash
cp .env.example .env            # then fill in the values below
docker compose -f docker/docker-compose.yml --env-file .env up -d --build
curl localhost:8000/ready
```

`--env-file .env` is not optional: Compose resolves a bare `.env` relative to the
compose file, so without the flag it reads `docker/.env`.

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
  models are served through cross-region inference profiles.
- Leave `GENERATION_MODEL` unset with Bedrock — it takes precedence over
  `BEDROCK_MODEL_ID`.

Then upload the labels:

```bash
for f in data/fda/pdf/*.pdf; do curl -s -F "file=@$f" localhost:8000/v1/documents; echo; done
```

The UI is at `http://localhost:8501` (the `ui` service).

### The UI

`apps/ui/app.py` is a Streamlit page for asking questions: a question box with
example questions, the answer with its `[n]` citations, a grounding and
coverage line, the sources (label, page, section, figure or table) with their
text, and a clear "No answer from the labels" when the system refuses. The
sidebar restricts the labels searched and shows whether the API is ready and
which reranker and model it runs.

It is an HTTP client of the API and never imports `src/`. Locally it calls
`API_URL` without a token. With `COGNITO_REGION` and `COGNITO_APP_CLIENT_ID`
set (the AWS deployment) it shows a sign-in form first: username and password
go to Cognito's public sign-in API (`apps/ui/cognito.py`, standard library
only, no AWS credentials), a first sign-in sets a permanent password, and the
user's ID token goes to the API, which verifies it. The token is refreshed
before it expires; a refused one brings the sign-in form back.

```bash
uv pip install -r apps/ui/requirements.txt
API_URL=http://localhost:8000 streamlit run apps/ui/app.py
```

---

## Deploying to AWS

A low-cost, end-to-end deployment for demos: one EC2 instance runs the compose
stack from ECR images, created and destroyed with Terraform
(`infra/terraform/`), deployed by GitHub Actions.

```
pull request ─► CI: lint, tests, eval gate
merge to main ─► CI ─► Deploy: build 3 images ─► ECR ─► SSM on the instance:
                       deploy.sh <sha> ─► smoke.sh (real models loaded?) ─► ingest.sh
```

### Deployed architecture

```
                         ┌──────────────────── GitHub ─────────────────────┐
  pull request ────────► │ CI: ruff · pytest · eval gate (vs baseline.json) │
  merge to main ───────► │ Deploy: build api, worker, ui images             │
                         └───────┬───────────────────────────────┬─────────┘
                                 │ OIDC → deploy role (no keys)  │ SSM send-command
                                 ▼                               ▼
                       ┌───────────────────┐    ┌─────────── EC2 t3.large (default VPC) ───────────┐
                       │ ECR: api · worker │───►│  deploy.sh → smoke.sh → ingest.sh                │
                       │      · ui         │pull│                                                   │
                       └───────────────────┘    │  ui :8501 ──► api :8000 (127.0.0.1 only)          │
                                                │   │            │  hybrid search · rerank (CPU)    │
   Browser (one allowed IP) ──HTTP :8501──────► │   │            ▼                                  │
        │                                       │   │         qdrant ◄── worker ◄── redis           │
        │ sign-in (USER_PASSWORD_AUTH)          │   │                      │ parse · embed · index  │
        ▼                                       └───┼──────────────────────┼────────────────────────┘
  ┌──────────────┐  ID token, verified by the API   │  instance role       │
  │ Cognito user │◄─────────────────────────────────┘  (no keys on disk)   │
  │ pool         │                                    ▼                     ▼
  └──────────────┘        ┌──────────────────┐  ┌──────────────────────────────────────┐
                          │ Bedrock: Claude  │  │ S3: corpus/ (label PDFs)             │
                          │ Sonnet (answers, │  │     {tenant}/versions/…/figures/*.png│
                          │ reads figures)   │  └──────────────────────────────────────┘
                          └──────────────────┘  CloudWatch: container logs · error and
                                                health alarms · monthly budget alert
```

| Piece | Choice | Why |
|---|---|---|
| Compute | One EC2 `t3.large` running the compose stack | The cheapest shape that runs the whole lifecycle; the same images as local |
| Images | ECR, built by GitHub Actions | The API image bakes in the reranker and embedder, so it starts offline |
| Deploys | GitHub OIDC → IAM role → SSM | No AWS keys in GitHub, no SSH port on the instance |
| Figures and labels | S3 | The worker and the API share no disk; both read the bucket through the instance role |
| Sign-in | Cognito, admin-created users | No self sign-up on a demo; the API verifies the ID token and reads the tenant from it |
| Exposure | UI port only, one IP, plain HTTP | HTTPS needs a domain, a certificate and usually a load balancer; left out to keep the cost near zero |

- **Runtime:** EC2 `t3.large` in the default VPC; only the UI port, only from
  your IP; no SSH (SSM). The instance role reaches Bedrock, the documents
  bucket, ECR and CloudWatch; no keys on the instance.
- **Sign-in:** Amazon Cognito; the UI signs users in and the API verifies their
  ID token.
- **Operations:** container logs in CloudWatch (7 days), alarms on application
  errors and instance health, and a monthly budget alert.
- **Cost:** ~$0.08 per running hour plus ~$4 a month for disk and images;
  Bedrock ~$0.01 per question. Stop the instance between demos, or
  `terraform destroy`.

Steps, costs and notes: [`infra/terraform/README.md`](infra/terraform/README.md).

## Using the API

Interactive docs at `http://localhost:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/documents` | Multipart upload. Stores the PDF, queues ingestion, returns `202` with a `job_id` |
| `POST` | `/v1/documents/upload-url` | Presigned PUT URL, so large files never pass through the API |
| `POST` | `/v1/documents/commit` | Queue ingestion of an object uploaded via the presigned URL. Rejects keys outside the caller's tenant prefix |
| `GET` | `/v1/documents/jobs/{job_id}` | Ingestion job status |
| `GET` | `/v1/documents` | Indexed chunk count for the caller's scope |
| `POST` | `/v1/chat` | Ask: answer, citations, coverage, abstention, latencies, token counts |
| `POST` | `/v1/chat/stream` | Same, streamed with stage progress (SSE) |
| `POST` | `/v1/chat/search` | Retrieval only, no LLM call |
| `GET` | `/health` | Liveness |
| `GET` | `/ready` | Readiness: Qdrant reachable; reports the active embedder, reranker and generator |

Chat request body (only `question` is required; `document_ids` restricts
retrieval to those labels):

```json
{"question": "When should the ELIQUIS dose for atrial fibrillation be reduced?",
 "top_k": 6, "include_images": true, "document_ids": ["eliquis"]}
```

**Auth.** Requests carry an Amazon Cognito ID or access token:
`Authorization: Bearer <jwt>`. The API checks the RS256 signature against the
user pool's published keys, the issuer, the expiry and that the token was
issued for `COGNITO_APP_CLIENT_ID`, then acts as the tenant in the
`custom:tenant_id` claim, with workspaces from `custom:workspaces` and roles from
the user's Cognito groups. A token without a tenant is refused (403) unless
`AUTH_DEFAULT_TENANT` is set. Outside `ENVIRONMENT=local`, an API without a
configured user pool refuses every request. With `ENVIRONMENT=local`, requests
without a token run as the default tenant.

### `ask.sh`

```bash
./ask.sh "What is the half-life of rivaroxaban in elderly patients?"
./ask.sh                      # no arguments: four demo questions, one unanswerable
```

Prints the answer with inline `[n]` markers, each source's page, section and
score, then citation coverage, grounding, latency and token counts. Needs the
stack running with the labels ingested.

---

## Notebooks

| Notebook | What it shows |
|---|---|
| `00_fda_data_discovery.ipynb` | The corpus before any parsing decision: SPL metadata, text layer per page, document parts, sections, tables and figures against the SPL counts |
| `01_pipeline_walkthrough.ipynb` | The real code in `src/`, one stage at a time on the three labels |
| `02_end_to_end.ipynb` | The running system: what the worker indexed, three questions through the API (a figure, a table, a refusal) with their answers and images, retrieval scores, the CI eval gate, the CI and Deploy workflows, the Terraform resources, and what the AWS run measured |

`01` sections: 1–2 PDFs and the OCR gate · 3 full parse · 4 sections and
Highlights · 5 figures · 6 tables · 7 chunks · 8 embedding and indexing ·
9 tenant isolation · 10 hybrid vs reranked retrieval on a section question ·
11 abstention calibration · 12 the exact prompt and answers · 13 the
retrieval eval by label and content type · 14 placeholders. It needs no Docker:
Qdrant runs in memory and artifacts go to `notebooks/_output/` (git-ignored).
`02` needs the Docker stack with the labels ingested, and makes three Bedrock
calls (~$0.03).

**Kernel.** Register the project's `.venv` once:

```bash
uv pip install ipykernel matplotlib
python -m ipykernel install --user --name multimodal-rag \
  --display-name "Multimodal RAG (.venv)" --env PYTHONPATH "$PWD"
```

Knobs at the top of `01`: `USE_RERANKER` (first run downloads ~2 GB), `USE_LLM`
(three real LLM calls, ~$0.02), `RUN_FULL_EVAL` (free, ~6 minutes with reranking).

---

## Evaluation

### The golden set

`evaluation/golden_set.jsonl`, one JSON object per line:

```json
{"id": "eliquis_12", "question": "In ARISTOTLE, what were the major bleeding rates and hazard ratio for ELIQUIS versus warfarin?",
 "expected_source": {"document_id": "eliquis", "pages": [12]},
 "expected_answer": "Major bleeding: 327 (2.13 per 100 patient-years) with ELIQUIS vs 462 (3.09) with warfarin; HR 0.69 (95% CI 0.60, 0.80), p<0.0001.",
 "content_type": "table", "difficulty": "medium", "unanswerable": false,
 "evidence": ["Table 2: Bleeding Events in Patients with Nonvalvular Atrial Fibrillation", "327 (2.13)"],
 "expected_numbers": ["327", "2.13", "462", "3.09", "0.69"]}
```

- **53 questions**: 16 Eliquis, 15 Xarelto, 14 Keytruda answerable (text,
  12 tables, 2 figures) and 8 unanswerable — a price, off-label use, grapefruit,
  a head-to-head trial no label reports, a made-up trial, reversal agents, a
  disease no label covers, and a patient-specific question.
- **Verified**: each answerable item lists exact evidence quotes, and its pages
  are where those quotes are printed. `python -m evaluation.golden_check
  evaluation/golden_set.jsonl data/fda/pdf` checks every quote is on an expected
  page; a test runs it in CI. Where a label prints the answer in several places
  (Highlights and body, How Supplied), every such page is listed.
- **Numbers**: `expected_numbers` lists what an answer must state; a test checks
  each `expected_answer` states its own.

### Metrics

| Metric | Meaning |
|---|---|
| Recall@k | Share of relevant pages found in the top k |
| nDCG@5 | Ranking quality of the top 5, each relevant page credited once |
| MRR / Hit@1 | 1 / rank of the first relevant hit; top result relevant |
| Correct abstention / false-answer rate | Unanswerable questions refused / answered (threshold refusals only in retrieval-only runs) |
| Missed-answer rate | Answerable questions refused |
| Citation coverage | Share of factual claims carrying a valid citation (needs generation) |
| Numeric exactness | Share of `expected_numbers` stated exactly: compared by value ("0.90" = "0.9"), never inside another number, with the unit after it, ranges whole (needs generation) |

### The CI gate

`python -m evaluation.gate` parses the three labels, indexes them in an
in-memory Qdrant, runs the golden set through **hybrid retrieval** (no reranker,
no LLM) and compares Recall@5, Recall@20, nDCG@5, MRR and Hit@1 with
`evaluation/baseline.json`. A drop of more than 0.02 fails. CI runs it on every
pull request (about 3 minutes; free). It covers what changes most — parsing,
tables, chunking, embedding, fusion. After an intended change, refresh the
baseline with `python -m evaluation.gate --update-baseline` and commit it with
the change.

### Running it

`run` evaluates against an existing index, so ingest first (`python
run_demo.py` writes `./data/qdrant`):

```bash
# retrieval only, free
python -m evaluation.runner run --config-id hybrid --qdrant-path ./data/qdrant --retrieval-only --no-rerank
python -m evaluation.runner run --config-id hybrid_rerank --qdrant-path ./data/qdrant --retrieval-only

# full run with generation: ~50 LLM calls, about $0.30 on Bedrock Sonnet
python -m evaluation.runner run --config-id bedrock_full --qdrant-path ./data/qdrant

# compare saved runs
python -m evaluation.runner compare evaluation/results/hybrid_*.json evaluation/results/hybrid_rerank_*.json

# recompute ABSTAIN_THRESHOLD (needs sentence-transformers, ~5 min)
python -m evaluation.runner calibrate --qdrant-path ./data/qdrant
```

Omit `--qdrant-path` to use the Qdrant server at `QDRANT_URL` (the Docker
stack). Results go to `evaluation/results/` (git-ignored) with the config and
the golden set's content hash, so runs on different golden-set versions are
never compared silently.

---

## Configuration reference

Settings are read from the environment and `.env` (`config/settings.py`,
validated at import). `python config/settings.py` prints what resolved.

| Variable | Default | Purpose |
|---|---|---|
| `ENVIRONMENT` | `local` | `local` / `dev` / `staging` / `prod`. `local` enables the auth bypass and readable logs |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `DATA_DIR` | `data/fda/pdf` | The label PDFs `run_demo.py` and the ingestion CLI read |
| `OUTPUT_DIR` | `data/parsed_pdf_output` | Parse artifacts, including rendered figures |
| `TESSERACT_CMD` | from `PATH` | Tesseract binary |
| `OCR_MIN_CHARS` | `100` | OCR a page with fewer selectable characters, unless that text has real words (a caption) |
| `OCR_SCAN_COVERAGE` | `0.85` | A page whose largest image covers this share is a scan and is re-OCR'd |
| `OCR_QUALITY_MARGIN` | `0.05` | On a scan, Tesseract replaces the text layer unless it scores this much lower |
| `OCR_LANGUAGE` / `OCR_TIMEOUT_SECONDS` | `eng` / `90` | Tesseract language; per-page timeout |
| `RENDER_SCALE` / `RENDER_FORMAT` | `2.0` / `webp` | Page render for OCR |
| `MIN_IMAGE_PIXELS` / `MAX_IMAGE_ASPECT_RATIO` | `100` / `10.0` | Smaller or thinner images are filtered as noise |
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_RATIO` | `512` / `0.15` | Chunk budget and overlap |
| `QDRANT_URL` / `QDRANT_API_KEY` / `QDRANT_COLLECTION` | `http://localhost:6333` / — / `chunks` | Vector store |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense model (384-dim). Changing it changes the vector width: recreate the collection |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder (needs `sentence-transformers`) |
| `DENSE_TOP_K` / `SPARSE_TOP_K` / `RRF_K` | `100` / `100` / `60` | Candidate lists and fusion constant |
| `RERANK_TOP_N` | `20` | Candidates the cross-encoder reorders; cost is linear in it (~0.45 s each on CPU) |
| `CONTEXT_TOP_K` | `6` | Sources passed to the model |
| `FIGURE_SLOT_WINDOW` | `10` | A figure ranked within this many replaces the last source when no figure made the cut. `0` disables |
| `COGNITO_USER_POOL_ID` / `COGNITO_APP_CLIENT_ID` / `COGNITO_REGION` | — / — / `AWS_REGION` | The user pool and app client tokens must come from. Required outside `local` |
| `AUTH_TENANT_CLAIM` / `AUTH_WORKSPACES_CLAIM` / `AUTH_DEFAULT_TENANT` | `custom:tenant_id` / `custom:workspaces` / — | Where the tenant and workspaces come from; a default tenant for single-tenant deployments |
| `ABSTAIN_THRESHOLD` | `0.62` | Refuse below this best rerank score. Recalibrate when the corpus or reranker changes |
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
pytest -q                                          # 246 tests, a few seconds, no Tesseract, server or network needed
ruff check . --isolated --select E9,F63,F7,F82     # the same lint CI runs
```

| File | Covers |
|---|---|
| `test_outline.py`, `test_highlights.py` | Headings only from the label's contents (hazard ratios, CIs, doses are not headings); sections carried across pages; Highlights split by their headings with `see_sections`; the contents list not chunked |
| `test_ocr_gate.py` | Scan detection, `text_quality`, text layer vs OCR; captions kept, blank pages OCR'd |
| `test_figures.py` | Figure captions (above, previous page, continued), rendering, image chunks, the figure slot |
| `test_tables.py` | Header promotion, two-row and blank-corner headers, layout boxes, joins across page breaks, captions, row groups per page |
| `test_retrieval.py` | One sigmoid on the cross-encoder's logits; the named-section match |
| `test_citations.py`, `test_generation.py` | Cited lists and tables, refusals, only sources the model received are citable |
| `test_gate.py` | The gate fails only on a drop larger than the tolerance |
| `test_golden_check.py`, `test_numeric_exactness.py` | The golden set matches the label PDFs; number matching rules |
| `test_calibration.py` | Threshold selection rule, sweep and AUC |
| `test_ui_cognito.py` | The UI's Cognito sign-in: tokens, first-sign-in new password, wrong password, refresh |
| `test_auth.py` | Cognito tokens: ID and access tokens accepted; wrong key, expired, wrong issuer, wrong app client, no tenant refused; fail closed without a user pool; local mode |
| `test_ingestion.py`, `test_tenant_isolation.py` | Dedupe by file content; two tenants ingesting the same label stay separate; a missing tenant filter raises |
| `test_parsing.py` | The fallback heading pattern for PDFs without a contents list |

`.github/workflows/ci.yml` runs on every pull request and push to `main`, as
two parallel jobs: **lint and test** (Python 3.12, ruff crash-class rules,
pytest) and **eval gate** (Tesseract, the retrieval eval against
`evaluation/baseline.json`; see [The CI gate](#the-ci-gate)).

---

## Adding labels

1. Download the label PDF from DailyMed into `data/fda/pdf/` (and its SPL zip if
   you want ground truth). The file name becomes the `document_id`.
2. Ingest: `python run_demo.py` (local) or upload through the API.
3. To evaluate, add questions to `evaluation/golden_set.jsonl` with exact
   `evidence` quotes and the pages they are printed on, then run
   `python -m evaluation.golden_check evaluation/golden_set.jsonl data/fda/pdf`.
   Name the drug in each question.
4. **A revised label** under the same file name is re-indexed and its old
   chunks removed. Re-ingesting an unchanged file is a no-op, even under a new name.
5. **Removing a label**: delete `data/qdrant` (or the collection) and re-ingest,
   or call `QdrantRepository.delete_document(tenant_id, document_id)`.

Recalibrate `ABSTAIN_THRESHOLD` after adding labels.

---

## Design decisions

**Section headings come from the label's own contents.** A section-shaped
number at the start of a line is often data: `0.69 (0.52, 0.90)` is a hazard
ratio, `5.1 (4.9, 6.0)` a median with its CI, `2.5 mg, yellow, round` a tablet.
A line is a heading only if its number is listed in "FULL PRESCRIBING
INFORMATION: CONTENTS" and its text starts like the listed title. Every chunk
inherits the section in force across page breaks, so a citation always names a
section. The contents list itself is not chunked: it is only headings and would
match any question that names a section.

**The Highlights are chunked by their own headings.** Each part (BOXED WARNING,
DOSAGE AND ADMINISTRATION, …) is its own chunk, titled "(continued)" when it
runs over the size budget or onto the next page, and records the sections its
statements cross-reference (`see_sections`: "(2.1, 5.2)"). A cross-reference
stays with the statement it closes.

**Text in reading order.** PyMuPDF's default order follows the file's content
stream; on Eliquis it put the Highlights headings and bullets before their text
and part of the Highlights after the contents list. `get_text(sort=True)`
reads top to bottom.

**A short text layer is not an empty one.** On a figure page the text layer is
often just the caption. OCR replaces a short layer only when it has fewer than
three real words, so a caption is never swapped for Tesseract's reading of a
Kaplan–Meier plot.

**OCR on scans, not on digital pages.** A length-only gate trusts a scanner's
noisy text layer; a coverage-only gate would OCR digital pages for nothing. The
gate combines "is this page a scan?" with a quality comparison of the two
readings; `text_quality` measures token shape, so it only ever chooses between
two readings of a scanned page.

**A table is not a pdfplumber grid.** pdfplumber returns one grid per page
region. Boxes drawn around text (Highlights, boxed warning) and empty layout
grids are dropped; a grid reaching the foot of a page followed by an uncaptioned
grid at the top of the next is the same table, joined with a repeated header
removed, and each row keeps its page so row-group chunks cite the right one.
Two-row headers ("KEYTRUDA 200 mg every 3 weeks" over "All Grades (%)") become
one name per column; a header is promoted only when it looks like labels and
unlike the row beneath. The caption is every line from "Table N:" to the
table's top edge: reading only the first line's block cut 44 of 174 captions,
losing trial names such as "AVERROES".

**A figure is what the label numbers.** Kaplan–Meier curves and forest plots
hold results the text does not repeat ("Number at risk", fold changes);
structures, carton art and IFU drawings have no "Figure N:" caption. Only
captioned images become image chunks; the caption is matched above the figure,
then at the foot of the previous page, then below. The chunk text is caption +
OCR text for retrieval; the rendered figure goes to the multimodal model.

**A figure slot in the context.** A figure chunk is short and its OCR noisy, so
the cross-encoder can rank it just below text on the same topic when only the
figure holds the answer. If no figure made the `CONTEXT_TOP_K` cut but one ranks
within `FIGURE_SLOT_WINDOW`, it replaces the last source.

**Named label sections move up.** For "What are the contraindications to
KEYTRUDA?" the cross-encoder scores a long adverse-reactions passage 0.97 and
`4 CONTRAINDICATIONS / None.` 0.81. When a question names one of the fixed label
sections exactly, that section's chunks get a 0.25 ordering bonus. Topic
headings ("1.1 Melanoma") are never matched — they pulled indications above
dosing answers — and abstention still uses the best rerank score. Reciprocal-rank
fusion of hybrid and rerank orders was measured and rejected (lower MRR).

**Abstention uses the reranker's probability, calibrated.** The reranker
returns raw logits with one sigmoid (a second sigmoid once squashed every score
into 0.50–0.73). The threshold is the highest that refuses no answerable
question whose evidence was retrieved.

**Citations are checked per claim.** Every `[n]` must point at a source the
model received (the context builder can drop the last sources when its text
budget runs out). A markdown list or table counts as one cited block when the
citation sits on its lead-in, an item or the line after it; headings are layout;
statements about the sources ("the label does not mention X", "the trials
referenced in the sources are …") are not claims. An answer that claims nothing
is a refusal: it is reported as an abstention and lists no sources.

**Numbers are compared exactly.** A drug-information answer with a wrong dose is
wrong however well it reads. Numeric exactness compares by value, never inside
another number ("0.69" is not in "10.69"), with the unit after it.

**Tenancy is in the payload before auth exists.** Every point carries
`tenant_id`, `workspace_id`, `version_id`, `acl_principals` and `effective_from`
from the first ingest; adding them after 100k documents means a full re-index.

**Authorization is structural.** `QdrantRepository` is the only module that holds
a Qdrant client; every filter is built inside it from a `UserContext`, and a
search without a `tenant_id` clause raises `TenantFilterMissing`. An isolation
bug in RAG does not error — it returns a fluent answer from another tenant's
documents — so the check is loud.

**Point ids are per tenant and workspace.** A point's id is a UUID of
`tenant_id | workspace_id | version_id | page | chunk_no`, so re-ingesting
upserts in place while the same label in two tenants never collides.

**Ingestion dedupes on file content.** The file is hashed first; an identical
file in the same tenant and workspace is `DEDUPLICATED` (no parse, no
embedding), even under a new name. A revised label under the same name is
re-indexed, then that document's chunks from other file hashes are deleted —
new chunks are written first, so the label never disappears from search.

**Object storage, not local disk.** API and worker run on separate hosts. Keys
are content-addressed (`{tenant_id}/originals/{sha256}.pdf`).

**Hybrid retrieval from the first ingest.** Qdrant cannot add a named vector to
existing points, so the collection is created with `dense` and `sparse`. The
repository refuses a vector-width mismatch with both numbers.

**Evaluation matches on page, not chunk id**, so the golden set survives
chunking changes; each relevant page is credited once (crediting it per chunk
produced nDCG above 1.0). RAGAS was evaluated and declined: LLM-as-judge metrics
are slow, costly and nondeterministic, poor properties for a build gate.

**Models are baked into the images.** Fargate storage is ephemeral, so the
embedder, BM25 and the reranker (~2.3 GB) are downloaded at build time into
`/models` (`HF_HOME`, `FASTEMBED_CACHE_PATH`) and loaded with
`HF_HUB_OFFLINE=1`: a task starts in seconds and needs no route to Hugging Face.
fastembed's default cache is under `/tmp`, which the build did not copy, so the
embedder used to be downloaded at every start — and without a network it falls
back to a hash stub that makes retrieval meaningless (`/ready` reports the
active embedder, so a deploy smoke test can catch that). The API image uses
CPU-only torch; Fargate has no GPU.

**Blocking work runs off the event loop.** Retrieval, reranking and the model
call take seconds of CPU or network; the chat handlers run them in FastAPI's
thread pool. Called directly from an `async` handler they froze every other
request, `/ready` included, for the length of a question.

**Celery favours correctness over throughput**: late acks with
`task_reject_on_worker_lost`, prefetch 1, and `max_tasks_per_child=50` because
PyMuPDF and the models leak.

---

## Known issues

**Abstention catches off-topic questions; the model handles the rest.** The
threshold refuses 4 of 8 unanswerable questions; the others reach the model,
which declined all but one in the last run. A refusal is recognised when the
answer makes no factual claim, or cites nothing and says it cannot answer; a
refusal that cites sources and words its "no" in an unanticipated way can still
be scored as an answer.

**Patient-specific questions get label facts.** Asked whether an 82-year-old,
58 kg patient should switch to XARELTO, the model declines to advise and then
quotes the relevant label passages with citations. Whether that is acceptable
or should be a plain refusal is a product decision; the golden set currently
counts it as a false answer.

**Tables reach the model as their chunks.** The context builder can replace a
table chunk with the full table (`table_uri`), but ingestion never sets
`table_uri`, so a large table is seen through its summary and the row groups
that were retrieved. Comparisons across a whole large table can miss rows.

**Compose hard-codes `EMBEDDING_MODEL`.** It is a literal in
`docker/docker-compose.yml`, so changing `.env` has no effect on the stack.

---

## Troubleshooting

**Notebook: everything shows `MISSING` / `No module named 'pandas'`.** The
notebook is on another kernel; select **Multimodal RAG (.venv)**.

**Notebook: `ImportError` right after `git pull`.** Restart the kernel and run
all cells from the top.

**Old answers or a dimension error after changing labels or models.** Delete
`data/qdrant` (local) or the collection (server) and re-ingest.

**Docker: settings from `.env` are ignored.** Pass `--env-file .env`.

**Docker: permission denied writing logs or output.** Containers run as uid
1001; scratch output goes to `/tmp/work`.

**Bedrock: model not found / on-demand throughput error.** Use the inference
profile id with its prefix (`global.anthropic…`) and leave `GENERATION_MODEL`
unset. `aws bedrock list-inference-profiles --region us-east-1` lists what your
account can reach.

**Apple Silicon: `cryptography` fails to build.** The interpreter is x86_64
under Rosetta:

```bash
python -c "import platform; print(platform.machine())"   # want arm64
uv python install cpython-3.12-macos-aarch64              # if it says x86_64
```

---

## Project layout

```
config/            settings.py — env-driven settings, validated at import
src/
  core/            models.py (typed domain objects) · context.py (tenancy)
  parsing/         page_text · ocr · outline · images · figures · tables · chunker · pipeline (ComplexPDFParser)
  ingestion/       embedder (fastembed, cached) · pipeline (parse → embed → index)
  repositories/    qdrant_repo (the only Qdrant client) · object_store (S3 / MinIO)
  retrieval/       service — hybrid search, RRF, rerank, section match, figure slot, abstention
  generation/      service (Bedrock / Anthropic / OpenAI / echo) · context_builder · citations
  workers/         Celery app and the ingest.document task
  api/             main.py · deps.py (Cognito auth) · routers/ (documents, chat)
  enrichment/ observability/ security/   placeholders for later phases
evaluation/        metrics · runner (CLI) · calibration · golden_check · golden_set.jsonl · results/ (git-ignored)
data/fda/          pdf/ (the three labels) · spl/ (their SPL XML); local Qdrant and parse output land in data/ (git-ignored)
notebooks/         00_fda_data_discovery · 01_pipeline_walkthrough · 02_end_to_end · _output/ (git-ignored)
tests/             pytest suite
apps/ui/           Streamlit UI (HTTP client of the API)
docker/            Dockerfile.api · Dockerfile.worker · Dockerfile.ui · docker-compose.yml (local) · docker-compose.aws.yml (the instance)
infra/terraform/   the AWS demo deployment: EC2, ECR, S3, Cognito, IAM (incl. GitHub OIDC), CloudWatch, budget
.github/workflows/ ci.yml — ruff, pytest, eval gate · deploy.yml — images to ECR, deploy over SSM
run_demo.py        ingest the labels locally and ask three questions
ask.sh             CLI against the API: question in, cited answer and metrics out
```

---

## Roadmap

| Phase | Scope | State |
|---|---|---|
| 1 | Label-aware parsing: sections, Highlights, tables, figures | ✅ |
| 2 | Identity, workspaces, document ownership (Postgres) | partial |
| 3 | Async ingestion: queue, worker, object storage | ✅ |
| 4 | Token verification, RBAC filtering, audit log | partial (tenant isolation ✅) |
| 5 | Hybrid + reranking, calibrated abstention | ✅ |
| 6 | Evaluation: verified golden set, numeric exactness, citations | ✅ |
| 7 | Deployment: reranker in images, eval regression gate, AWS (one EC2, Terraform, CD), figures in S3 | ✅ |
| 8 | Table store for cross-row questions, label version tracking | — |

The deployment runs end to end on AWS (see [Deploying to AWS](#deploying-to-aws));
what is left is product work: tables as a queryable store, and label versions.

---

## Not built, and why

**Reranked and generation evals in CI** — the gate runs hybrid retrieval only.
The reranked eval needs a 2 GB model and ~10 minutes of CPU per run, and the
generation eval costs Bedrock calls; both run on demand.

**PostgreSQL** — compose runs it, but no code uses it yet; document metadata
lives in Qdrant payloads. Needed for identity and the audit trail.

**OpenTelemetry** — deferred. Retrieval and generation timings are already
reported per query, and structlog correlates a request across API and worker.

---

## Stack

Python 3.12 · FastAPI · Celery · Redis · Qdrant · S3 / MinIO · PyMuPDF ·
Tesseract · pdfplumber · fastembed · sentence-transformers · AWS Bedrock
(Claude Sonnet) · Streamlit · Amazon Cognito · Pydantic · structlog · pytest ·
ruff · GitHub Actions · Docker Compose · Terraform · AWS EC2, ECR, S3, SSM,
CloudWatch

---

## Data sources

The labels are FDA prescribing information published on
[DailyMed](https://dailymed.nlm.nih.gov/) (U.S. National Library of Medicine),
downloaded as PDF and as the SPL zip:

| Label | DailyMed set id |
|---|---|
| Keytruda (pembrolizumab) | `9333c79b-d487-4538-a9f0-71b91a02b287` |
| Eliquis (apixaban) | `e9481622-7cc6-418a-acb6-c5450daae9b0` |
| Xarelto (rivaroxaban) | `10db92f9-2300-4a80-836b-673e1ae91610` |

`https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=<set id>` shows the
current version. Labels are revised often; the versions here are the ones in
[Corpus](#corpus).
