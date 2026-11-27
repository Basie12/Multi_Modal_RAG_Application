# Multimodal RAG for FDA Prescribing Information

**Cited, verifiable answers from FDA drug labels: text, tables and figures.**
Ask a question in plain language and get the exact dose, rate or hazard ratio,
with every claim cited to the page, section, table or figure it came from. When
the label does not say, the system refuses instead of guessing.

Built for drug-information teams (medical information, pharmacovigilance,
pharmacists) who need answers they can check. It answers from the labels only
and does not give medical advice.

---

## Highlights

| | |
|---|---|
| **Multimodal** | Reads Kaplan–Meier curves and forest plots as images, not just their captions; parses multi-page tables with two-row headers |
| **Verifiable** | Every claim carries a citation; a checker confirms each one points to evidence the model received |
| **Knows when to refuse** | A calibrated confidence gate refuses weak evidence before the model is called: no cost, no invented numbers |
| **Measured** | 53-question verified golden set; a CI gate blocks any change that lowers retrieval quality |
| **Secure by design** | Cognito sign-in, JWT verification that fails closed, tenant isolation enforced on every query |
| **Deployable** | Terraform and GitHub Actions take it from pull request to a running AWS stack, with no stored cloud keys |

## Results

Measured on a 53-question golden set (45 answerable with verified evidence, 8 unanswerable) over three labels: Keytruda, Eliquis and Xarelto (436 pages, 1,231 indexed chunks, 69 figures).

| Metric | Result |
|---|---|
| Numeric exactness (doses, rates, hazard ratios stated exactly) | **100%** |
| Retrieval Recall@5 (with reranking) | **0.93** (0.79 without) |
| First result correct (Hit@1) | **0.67** (0.49 without) |
| Claims carrying a valid citation | **90%** |
| Unanswerable questions correctly refused | **7 of 8** |
| Answerable questions wrongly refused | **1 of 45** (a failed model call) |

Full results, per-label slices and the threshold calibration: [docs/evaluation.md](docs/evaluation.md).

## How it works

A label is indexed once by the worker; every question is answered by the API
from what was stored.

```mermaid
flowchart TB
    subgraph index ["① Indexing a label · worker"]
        direction LR
        pdf["Label PDF"] --> parse["Parse<br/>text · sections ·<br/>tables · figures"] --> chunk["Chunk<br/>label · page · section"] --> embed["Embed<br/>dense + sparse"]
    end

    subgraph stores ["Storage"]
        direction LR
        qdrant[("Qdrant<br/>chunks + vectors,<br/>tenant-scoped")]
        s3[("S3 / MinIO<br/>PDFs + figure images")]
        qdrant ~~~ s3
    end

    subgraph answer ["② Answering a question · API"]
        direction LR
        q["Question"] --> search["Hybrid search<br/>dense + sparse"] --> rerank["Rerank<br/>top 20"] --> gate{"Score<br/>≥ 0.62?"}
        gate -- "no" --> refuse["Refuse<br/>no model call"]
        gate -- "yes" --> llm["Claude on Bedrock<br/>sources + figure images"] --> check["Citation<br/>check"] --> out["Cited<br/>answer"]
    end

    index -- "write" --> stores
    stores -- "read" --> answer
```

1. **Parse.** The label's own table of contents defines its sections. Tables are
   rebuilt across page breaks; numbered figures are rendered and stored as images.
2. **Index.** Chunks carry label, page and section, and are embedded as dense
   (bge-small) and sparse (BM25) vectors in Qdrant, scoped to the tenant.
3. **Retrieve.** Hybrid search fused with RRF, then a cross-encoder reranks the
   top 20 candidates.
4. **Refuse or answer.** Below a calibrated score (0.62) the system refuses. Otherwise
   Claude Sonnet on AWS Bedrock answers from numbered sources, figure images included.
5. **Verify.** Every `[n]` must cite a source the model received; coverage and
   grounding are returned with the answer.

Stage-by-stage detail and design decisions: [docs/architecture.md](docs/architecture.md).

## Deployment on AWS

```mermaid
flowchart TB
    subgraph github ["GitHub Actions"]
        direction LR
        pr["Pull request"] --> ci["CI<br/>tests · eval gate"] --> build["Merge to main<br/>build 3 images"]
    end

    subgraph aws ["AWS · created and destroyed by Terraform"]
        direction TB
        subgraph ec2 ["EC2 t3.large · Docker Compose"]
            direction LR
            ui["ui<br/>Streamlit"] --> api["api<br/>search · rerank"] --> qdrant[("qdrant")]
            redis[("redis")] --> worker["worker<br/>parse · embed"] --> qdrant
        end
        subgraph managed ["Managed services · reached through the instance role"]
            direction LR
            cognito["Cognito<br/>sign-in"]
            bedrock["Bedrock<br/>Claude"]
            s3[("S3<br/>PDFs · figures")]
            ecr[("ECR<br/>images")]
            cw["CloudWatch<br/>logs · alarms"]
            cognito ~~~ bedrock ~~~ s3 ~~~ ecr ~~~ cw
        end
        ec2 --- managed
    end

    browser(["Browser · one allowed IP"])
    github ~~~ browser
    github -- "OIDC role: push images, deploy over SSM" --> aws
    browser -- "HTTP :8501" --> ec2
```

| | |
|---|---|
| **Delivery** | Every pull request runs tests and the eval gate. A green merge to `main` builds three images, pushes them to ECR and deploys over SSM, followed by a smoke test that checks the real models are loaded |
| **Infrastructure** | Terraform: EC2, ECR, S3, Cognito, IAM, CloudWatch alarms and a budget alert. `terraform destroy` removes all of it |
| **Access** | Only the UI is exposed, to an allow-listed IP. No SSH, no AWS keys on the instance or in GitHub (OIDC and instance roles) |
| **Cost** | About $0.08 per running hour, plus about $0.01 per answered question on Bedrock |

Runbook: [infra/terraform/README.md](infra/terraform/README.md).

## Quickstart

Requires Docker with Compose v2, and AWS credentials with Bedrock access for generation.

```bash
cp .env.example .env    # set LLM_PROVIDER=bedrock, BEDROCK_MODEL_ID, AWS credentials
docker compose -f docker/docker-compose.yml --env-file .env up -d --build
for f in data/fda/pdf/*.pdf; do curl -s -F "file=@$f" localhost:8000/v1/documents; done
```

Open **http://localhost:8501** for the UI, or **http://localhost:8000/docs** for the API.

Running without Docker, configuration, the API reference, tests and adding labels: [docs/operations.md](docs/operations.md).

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat` | Ask a question: answer, citations, coverage, refusal reason, latency |
| `POST /v1/chat/search` | Retrieval only, with scores (no model call) |
| `POST /v1/documents` | Upload a label; indexing runs asynchronously |
| `GET /v1/documents/jobs/{id}` | Indexing status |
| `GET /ready` | Readiness, with the embedder, reranker and model in use |

```bash
curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"question": "When should the ELIQUIS dose for atrial fibrillation be reduced?"}'
```

## Security and tenancy

- **Authentication:** Amazon Cognito. The API verifies each token's signature, issuer, expiry and audience, and refuses every request if auth is not configured outside local development.
- **Tenant isolation:** the tenant comes from the token, never the request. Every Qdrant query is built with a mandatory tenant filter, and a query without one raises. Covered by tests.
- **Least privilege:** the instance and the deploy pipeline each have a scoped IAM role. The bucket is private and encrypted, and the API port is not exposed.

## Quality and testing

- **246 automated tests** (parsing, retrieval, citations, auth, tenancy, figure storage), run on every pull request with lint.
- **Eval regression gate:** CI measures retrieval on the golden set and fails the build if any metric drops more than 0.02 below `evaluation/baseline.json`.
- **Notebooks:** `00` profiles the labels; `01` walks through every pipeline stage; `02` runs the deployed system end to end, with real answers.

## Technology

| Layer | Technology |
|---|---|
| Parsing | PyMuPDF, pdfplumber, Tesseract |
| Retrieval | Qdrant (dense + sparse), fastembed (bge-small, BM25), bge-reranker-v2-m3 |
| Generation | Claude Sonnet on AWS Bedrock (Anthropic and OpenAI also supported) |
| Services | FastAPI, Celery, Redis, S3 / MinIO, Streamlit |
| Platform | Docker, Terraform, GitHub Actions, AWS (EC2, ECR, S3, Cognito, IAM, SSM, CloudWatch) |

## Project layout

```
src/            parsing · ingestion · retrieval · generation · api · workers
apps/ui/        Streamlit UI
evaluation/     golden set, metrics, runner, CI gate
infra/terraform AWS deployment
docker/         images and compose files
notebooks/      00 data · 01 pipeline · 02 end to end
docs/           architecture · evaluation · operations
tests/          pytest suite
```

## Roadmap

- Tables as a queryable store, for comparisons across whole tables
- Label version tracking, so answers name the label revision they come from
- HTTPS and a load balancer for multi-user production deployments

Known limitations: [docs/architecture.md](docs/architecture.md#known-issues).

## Data

Labels are FDA prescribing information from [DailyMed](https://dailymed.nlm.nih.gov/)
(U.S. National Library of Medicine): Keytruda (`9333c79b-d487-4538-a9f0-71b91a02b287`),
Eliquis (`e9481622-7cc6-418a-acb6-c5450daae9b0`) and Xarelto
(`10db92f9-2300-4a80-836b-673e1ae91610`). Versions and counts are listed in
[docs/architecture.md](docs/architecture.md#corpus).
