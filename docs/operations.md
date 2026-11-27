# Operations guide

Running, configuring and extending the system locally. For the AWS deployment see [`infra/terraform/README.md`](../infra/terraform/README.md).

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
`evaluation/baseline.json`; see [The CI gate](evaluation.md#the-ci-gate)).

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
