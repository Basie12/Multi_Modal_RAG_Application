# Multimodal RAG for FDA Prescribing Information

Ask a question about an FDA drug label and get the exact answer (dose, rate,
hazard ratio), with every claim cited to the page, table or figure it came from.
When the label doesn't say, the system refuses instead of guessing.

Built for drug-information teams who need answers they can verify. It answers
from the labels only and does not give medical advice.

## Demo

[![Watch the demo: cited answers from FDA labels](https://img.youtube.com/vi/tLp7N0-A1y0/maxresdefault.jpg)](https://www.youtube.com/watch?v=tLp7N0-A1y0)

## Highlights

- **Multimodal:** reads tables across page breaks, and figures (survival curves, forest plots) as images
- **Verifiable:** every claim is cited, and each citation is checked against the evidence
- **Refuses safely:** weak evidence is refused before the model is called
- **Measured:** a verified golden set, with a CI gate that blocks quality regressions
- **Secure:** Cognito sign-in, token verification, tenant isolation on every query
- **Deployable:** Terraform and GitHub Actions, from pull request to AWS, with no stored keys

## Results

53-question golden set over the Keytruda, Eliquis and Xarelto labels (436 pages).

| Metric | Result |
|---|---|
| Numbers stated exactly (doses, rates, hazard ratios) | **100%** |
| Correct evidence in the top 5 (Recall@5) | **0.93** |
| Claims with a valid citation | **90%** |
| Unanswerable questions refused | **7 of 8** |
| Answerable questions refused | **1 of 45** |

Details: [docs/evaluation.md](docs/evaluation.md)

## How it works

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

**Indexing:** each label is parsed into sections, tables and figures, then
chunked and embedded. Figure images go to object storage.

**Answering:** hybrid search, reranking, then a confidence check. Below the
threshold the system refuses; otherwise Claude answers from the cited sources,
including figure images, and every citation is verified.

Details: [docs/architecture.md](docs/architecture.md)

## Deployment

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

- **CI/CD:** tests and an eval gate on every pull request; a merge to `main` builds the images, deploys them and runs a smoke test
- **Infrastructure:** Terraform (EC2, ECR, S3, Cognito, IAM, CloudWatch), removed with one `terraform destroy`
- **Access:** only the UI is exposed, to an allow-listed IP; no SSH, no long-lived keys
- **Cost:** about $0.08 per hour while running, plus about $0.01 per question

Runbook: [infra/terraform/README.md](infra/terraform/README.md)

## Quickstart

Requires Docker and AWS credentials with Bedrock access.

```bash
cp .env.example .env    # set LLM_PROVIDER=bedrock, BEDROCK_MODEL_ID and AWS credentials
docker compose -f docker/docker-compose.yml --env-file .env up -d --build
for f in data/fda/pdf/*.pdf; do curl -s -F "file=@$f" localhost:8000/v1/documents; done
```

UI: http://localhost:8501 · API docs: http://localhost:8000/docs

## Technology

| Layer | Stack |
|---|---|
| Parsing | PyMuPDF, pdfplumber, Tesseract |
| Retrieval | Qdrant, fastembed (bge-small + BM25), bge-reranker-v2-m3 |
| Generation | Claude Sonnet on AWS Bedrock |
| Services | FastAPI, Celery, Redis, S3 / MinIO, Streamlit |
| Platform | Docker, Terraform, GitHub Actions, AWS |

## Documentation

| Guide | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Corpus, pipeline stages, design decisions, limitations, roadmap |
| [Evaluation](docs/evaluation.md) | Golden set, metrics, full results, threshold calibration |
| [Operations](docs/operations.md) | Setup, API reference, configuration, tests, adding labels, troubleshooting |
| [AWS runbook](infra/terraform/README.md) | Deploy, sign in, stop and tear down |
| [Notebooks](notebooks/) | `00` the data · `01` the pipeline · `02` the running system, end to end |

## Data

Prescribing information from [DailyMed](https://dailymed.nlm.nih.gov/)
(U.S. National Library of Medicine). Label versions are listed in
[docs/architecture.md](docs/architecture.md#corpus).

## License

[MIT](LICENSE)
