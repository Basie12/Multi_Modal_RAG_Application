# -*- coding: utf-8 -*-
"""
template.py

Scaffolds the V2 production folder structure for the multimodal RAG platform.

Safe to run repeatedly:
  - Never overwrites a file that already has content.
  - Creates directories only if missing.
  - Reports what it created, skipped, and what still needs manual migration.

Usage:
    python template.py                 # create the structure
    python template.py --dry-run       # show what would happen, change nothing
    python template.py --root ../other # target a different project root
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("template")


# ============================================================
# Structure definition
# ============================================================

# Files to create. Directories are inferred from these paths.
# Value is the placeholder content written ONLY when the file is
# absent or empty. Files with existing content are never touched.
FILES: dict[str, str] = {
    # ---------- project root ----------
    ".env.example": (
        "# Copy to .env for local development. Never commit .env.\n"
        "# Real secrets live in Secrets Manager / Vault in every deployed env.\n\n"
        "ENVIRONMENT=local\n"
        "LOG_LEVEL=INFO\n\n"
        "# --- Postgres ---\n"
        "POSTGRES_DSN=postgresql+asyncpg://rag:rag@localhost:5432/rag\n\n"
        "# --- Qdrant ---\n"
        "QDRANT_URL=http://localhost:6333\n"
        "QDRANT_API_KEY=\n"
        "QDRANT_COLLECTION=chunks\n\n"
        "# --- Object storage (S3 / MinIO) ---\n"
        "S3_ENDPOINT_URL=http://localhost:9000\n"
        "S3_BUCKET=rag-docs\n"
        "AWS_REGION=us-east-1\n\n"
        "# --- Redis (queue + cache) ---\n"
        "REDIS_URL=redis://localhost:6379/0\n\n"
        "# --- Parsing ---\n"
        "TESSERACT_CMD=\n"
        "OCR_MIN_CHARS=100\n"
        "RENDER_SCALE=2.0\n\n"
        "# --- Models ---\n"
        "EMBEDDING_MODEL=BAAI/bge-large-en-v1.5\n"
        "RERANKER_MODEL=BAAI/bge-reranker-v2-m3\n"
        "GENERATION_MODEL=\n"
        "LLM_API_KEY=\n\n"
        "# --- Auth ---\n"
        "OIDC_ISSUER=\n"
        "OIDC_AUDIENCE=\n"
        "JWT_PUBLIC_KEY=\n"
    ),

    # ---------- config ----------
    "config/__init__.py": "",
    "config/settings.py": (
        '"""Environment-driven settings. Replaces every hardcoded path in V1."""\n'
    ),
    "config/versions/.gitkeep": "",
    "config/versions/cfg_baseline.yaml": (
        "# Versioned retrieval configuration. Every eval run records a config_id\n"
        "# so releases are comparable. Change ONE field per experiment.\n"
        "config_id: cfg_baseline\n"
        "embedder: BAAI/bge-large-en-v1.5\n"
        "chunking:\n"
        "  size: 512\n"
        "  overlap: 0.15\n"
        "  strategy: clause_boundary\n"
        "retrieval:\n"
        "  dense_k: 100\n"
        "  sparse_k: 100\n"
        "  fusion: rrf\n"
        "  rrf_k: 60\n"
        "reranker:\n"
        "  model: BAAI/bge-reranker-v2-m3\n"
        "  top_n: 50\n"
        "  out_k: 6\n"
        "  tau: 0.35\n"
        "generator:\n"
        "  temperature: 0.1\n"
        "prompt_version: p_001\n"
    ),

    # ---------- migrations ----------
    "alembic/README.md": (
        "# Database migrations\n\n"
        "`alembic init alembic` then point `sqlalchemy.url` at settings.POSTGRES_DSN.\n"
        "Schema is defined in section 3 of the design document.\n"
    ),
    "alembic/versions/.gitkeep": "",

    # ---------- src ----------
    "src/__init__.py": "",

    # API layer -- takes over what Streamlit does in V1
    "src/api/__init__.py": "",
    "src/api/main.py": '"""FastAPI application entrypoint."""\n',
    "src/api/deps.py": (
        '"""Request dependencies. Verifies the JWT and builds UserContext.\n\n'
        "tenant_id is derived HERE from the verified token, never from the\n"
        'request body or a client-settable header."""\n'
    ),
    "src/api/routers/__init__.py": "",
    "src/api/routers/documents.py": '"""Presigned upload, commit, versions, ACL, legal hold."""\n',
    "src/api/routers/chat.py": '"""Query, streaming answers, conversation history, feedback."""\n',
    "src/api/routers/jobs.py": '"""Ingestion job status and SSE progress."""\n',
    "src/api/routers/admin.py": '"""Analytics, quotas, audit export."""\n',

    # Core domain
    "src/core/__init__.py": "",
    "src/core/context.py": (
        '"""UserContext: tenant_id, user_id, workspace_ids, principals, as_of.\n\n'
        'Constructed once per request from the verified token. Passed everywhere."""\n'
    ),
    "src/core/models.py": (
        '"""Pydantic domain models. Replaces V1\'s Dict[str, Any] returns so\n'
        'schema errors surface at parse time rather than at index time."""\n'
    ),

    # Parsing -- split from V1 parsing.py by cost profile
    "src/parsing/__init__.py": "",
    "src/parsing/page_text.py": '"""PyMuPDF selectable text + page render. Fast, CPU-light."""\n',
    "src/parsing/ocr.py": (
        '"""Tesseract OCR. Slow and CPU-bound -- invoke ONLY when selectable\n'
        'text is below OCR_MIN_CHARS. Unconditional OCR is V1\'s largest cost defect."""\n'
    ),
    "src/parsing/tables.py": '"""pdfplumber table extraction. Handles multi-row and merged headers."""\n',
    "src/parsing/images.py": '"""Embedded image extraction with content-hash dedupe and noise filtering."""\n',
    "src/parsing/chunker.py": (
        '"""Clause-boundary chunking with contextual prefix and bbox capture.\n'
        'Absent in V1, where one page equalled one Document."""\n'
    ),

    # Enrichment -- new in V2
    "src/enrichment/__init__.py": "",
    "src/enrichment/vision_caption.py": '"""VLM captions for images. Rate-limited, capped concurrency."""\n',
    "src/enrichment/table_summary.py": '"""Table summaries, schema inference, normalized Parquet output."""\n',
    "src/enrichment/clause_typing.py": '"""Section ref extraction and clause_type classification."""\n',

    # Ingestion -- orchestration only
    "src/ingestion/__init__.py": "",
    "src/ingestion/pipeline.py": '"""Ingestion orchestration. Fans out per page, fans in on completion."""\n',
    "src/ingestion/state.py": (
        '"""Job state machine: uploaded -> validating -> parsing -> chunking ->\n'
        'enriching -> indexing -> ready, plus deduplicated / partial / failed."""\n'
    ),
    "src/ingestion/versioning.py": (
        '"""Content hashing, page-level diffing, effective dating, atomic cutover."""\n'
    ),

    # Retrieval
    "src/retrieval/__init__.py": "",
    "src/retrieval/service.py": (
        '"""search(query, ctx) -- the ONLY public retrieval entry point.\n'
        'No caller may supply a raw filter."""\n'
    ),
    "src/retrieval/hybrid.py": '"""Dense + sparse prefetch with RRF fusion in a single Qdrant query."""\n',
    "src/retrieval/rerank.py": '"""Cross-encoder reranking and the abstention threshold."""\n',
    "src/retrieval/definitions.py": (
        '"""Defined-term linking. Pulls a contract\'s own definitions into context\n'
        'so redefined terms are not answered with their ordinary meaning."""\n'
    ),
    "src/retrieval/filters.py": (
        '"""Builds the ACL + tenant + temporal filter. Nothing else may construct\n'
        'a Qdrant filter."""\n'
    ),

    # Generation
    "src/generation/__init__.py": "",
    "src/generation/service.py": '"""Prompt assembly, streaming, model failover."""\n',
    "src/generation/context_builder.py": (
        '"""Assembles text chunks, hydrated tables, and IMAGE BYTES.\n'
        'Retrieve on text, generate on pixels."""\n'
    ),
    "src/generation/citations.py": '"""Structured citations: chunk_id, document_id, page_no, bbox."""\n',

    # Repositories -- the enforcement layer V1 lacks entirely
    "src/repositories/__init__.py": "",
    "src/repositories/qdrant_repo.py": (
        '"""Wraps the Qdrant client. Raises if a search arrives without a\n'
        'tenant_id must-clause. No other module may import the raw client."""\n'
    ),
    "src/repositories/postgres_repo.py": '"""System of record access: documents, versions, chunks, jobs, ACL."""\n',
    "src/repositories/object_store.py": '"""Content-addressed S3/MinIO access and scoped signed URLs."""\n',

    # Workers
    "src/workers/__init__.py": "",
    "src/workers/app.py": '"""Celery/Arq application. Queue classes: parse.cpu, enrich.io, embed.batch."""\n',
    "src/workers/tasks/__init__.py": "",
    "src/workers/tasks/parse.py": '"""Per-page parse task. Idempotent on (version_id, page_no, stage)."""\n',
    "src/workers/tasks/enrich.py": '"""Captioning and table summarization. Concurrency-capped."""\n',
    "src/workers/tasks/embed.py": '"""Batched embedding with chunk_sha256 cache."""\n',
    "src/workers/tasks/index.py": '"""Qdrant upsert with deterministic point IDs."""\n',

    # Security
    "src/security/__init__.py": "",
    "src/security/auth.py": '"""OIDC token verification, principal resolution, API key validation."""\n',
    "src/security/secrets.py": '"""Secrets Manager / Vault client. No secret ever lives in code or an image."""\n',
    "src/security/audit.py": (
        '"""Append-only audit emission. Every retrieval logs the filter that was\n'
        'applied and the chunk IDs returned."""\n'
    ),

    # Observability
    "src/observability/__init__.py": "",
    "src/observability/tracing.py": '"""OpenTelemetry setup. One trace_id from ingress to LLM call."""\n',
    "src/observability/metrics.py": '"""Latency, cost, and throughput instrumentation."""\n',

    # ---------- evaluation ----------
    "evaluation/__init__.py": "",
    "evaluation/runner.py": (
        '"""Golden-set eval runner. Records (config_id, golden_set_version,\n'
        'commit_sha) so releases are comparable."""\n'
    ),
    "evaluation/metrics.py": '"""Recall@k, nDCG@k, MRR, RAGAS, citation correctness, false-answer rate."""\n',
    "evaluation/golden_set.jsonl": (
        '{"id": "eval_001", "question": "What is the notice period for termination '
        'for convenience in the Acme MSA?", "expected_source": {"document_id": '
        '"d_placeholder", "page_no": 12, "chunk_ids": ["c_placeholder"]}, '
        '"expected_answer": "Sixty (60) days written notice.", "answer_type": '
        '"extractive", "content_type": "text", "clause_type": "termination", '
        '"difficulty": "easy"}\n'
    ),

    # ---------- prompts ----------
    "prompt_library/__init__.py": "",
    "prompt_library/versions/.gitkeep": "",

    # ---------- apps ----------
    "apps/streamlit_admin/app.py": (
        '"""Streamlit admin/demo UI. HTTP client only -- it calls the API and\n'
        'never imports src.parsing, src.retrieval, or src.generation."""\n'
    ),
    "apps/streamlit_admin/requirements.txt": "streamlit\nrequests\n",

    # ---------- infra ----------
    "docker/Dockerfile.api": "# FastAPI service image\n",
    "docker/Dockerfile.worker": "# Worker image -- includes tesseract-ocr and poppler-utils\n",
    "docker/docker-compose.yml": (
        "# Local stack: postgres, qdrant, minio, redis, api, worker\n"
    ),

    # ---------- tests ----------
    "tests/__init__.py": "",
    "tests/conftest.py": '"""Shared fixtures: two tenants with deliberately overlapping content."""\n',
    "tests/test_tenant_isolation.py": (
        '"""The cross-tenant leak test.\n\n'
        "Provisions Tenant A and Tenant B with overlapping boilerplate, identical\n"
        "vendor names, and adjacent incident IDs, then asserts B's queries return\n"
        "zero A-owned chunk IDs across the dense, sparse, fused, reranked, and\n"
        "cached paths. Runs on every PR touching retrieval.\n"
        '"""\n'
    ),
    "tests/test_parsing.py": "",
    "tests/test_retrieval.py": "",
    "tests/test_ingestion.py": "",
}

# Directories that must exist even if they hold no tracked files.
EXTRA_DIRS: list[str] = [
    "data",
    "logs",
]

# Files whose V1 content must be migrated by hand, not by this script.
MIGRATION_NOTES: list[tuple[str, str]] = [
    (
        "src/parsing.py",
        "Split into src/parsing/{page_text,ocr,tables,images,chunker}.py. "
        "The original is left untouched -- move the code, then delete it.",
    ),
    (
        "src/ingestion.py",
        "Move to src/ingestion/pipeline.py once implemented.",
    ),
    (
        "src/retriever.py",
        "Move to src/retrieval/service.py. It must stop calling Qdrant directly; "
        "route through src/repositories/qdrant_repo.py.",
    ),
    (
        "src/generation.py",
        "Move to src/generation/service.py.",
    ),
]


# ============================================================
# Scaffolding
# ============================================================

def scaffold(root: Path, dry_run: bool = False) -> tuple[int, int, int]:
    """Create the structure. Returns (dirs_created, files_created, files_skipped)."""
    dirs_created = files_created = files_skipped = 0

    all_dirs = {root / Path(p).parent for p in FILES}
    all_dirs |= {root / d for d in EXTRA_DIRS}

    for directory in sorted(all_dirs):
        if directory.exists():
            continue
        logger.info("mkdir  %s", directory.relative_to(root))
        if not dry_run:
            directory.mkdir(parents=True, exist_ok=True)
        dirs_created += 1

    for rel_path, content in FILES.items():
        path = root / rel_path

        # Never clobber a file that already has content, and don't rewrite
        # intentionally-empty placeholders on every run.
        if path.exists() and (path.stat().st_size > 0 or content == ""):
            logger.debug("skip   %s (exists)", rel_path)
            files_skipped += 1
            continue

        logger.info("write  %s", rel_path)
        if not dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        files_created += 1

    return dirs_created, files_created, files_skipped


def report_migrations(root: Path) -> None:
    """Flag V1 modules that need manual migration, and any import shadowing."""
    pending = [(p, note) for p, note in MIGRATION_NOTES if (root / p).exists()]
    if not pending:
        return

    # A module and a package with the same name cannot coexist safely.
    # Python resolves the PACKAGE first, so src/parsing/ silently shadows
    # src/parsing.py and the V1 code stops being importable.
    shadowed = [
        p for p, _ in pending
        if (root / p).is_file() and (root / p).with_suffix("").is_dir()
    ]

    logger.info("")
    logger.info("Manual migration required -- these V1 files were NOT modified:")
    for rel_path, note in pending:
        size = (root / rel_path).stat().st_size
        logger.info("  %s (%d bytes)", rel_path, size)
        logger.info("      %s", note)

    if shadowed:
        logger.warning("")
        logger.warning("IMPORT SHADOWING -- resolve before running anything:")
        for rel_path in shadowed:
            pkg = Path(rel_path).with_suffix("")
            logger.warning(
                "  %s and %s/ both exist. Python imports the PACKAGE, so the "
                "module's code is now unreachable.",
                rel_path,
                pkg,
            )
        logger.warning(
            "  Move the code into the package, then delete the .py file."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scaffold the V2 production folder structure."
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Project root to scaffold into (default: current directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be created without writing anything.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        raise SystemExit(f"Root does not exist: {root}")

    logger.info("Scaffolding into %s%s", root, "  [DRY RUN]" if args.dry_run else "")
    logger.info("")

    dirs_created, files_created, files_skipped = scaffold(root, args.dry_run)

    logger.info("")
    logger.info(
        "Done. %d directories, %d files created, %d skipped (already had content).",
        dirs_created,
        files_created,
        files_skipped,
    )

    report_migrations(root)


if __name__ == "__main__":
    main()