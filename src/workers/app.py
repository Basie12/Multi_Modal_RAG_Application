# -*- coding: utf-8 -*-
"""Celery application and ingestion tasks.

This is what moves parsing off the request path. The API writes a job
record, enqueues, and returns 202 in milliseconds; a worker picks it up
and spends however long it takes.

    celery -A src.workers.app worker --loglevel=info -Q parse.cpu,embed.batch,index.write
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from celery import Celery
from celery.signals import worker_process_init

from config.settings import settings
from logger.custom_logger import CustomLogger, bind_context, clear_context
from src.core.context import IngestContext
from src.ingestion.state import JobState, get_job_store

logger = CustomLogger().get_logger(__name__)

BROKER_URL = settings.redis_url or "redis://localhost:6379/0"

app = Celery("rag", broker=BROKER_URL, backend=BROKER_URL)

app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Tasks here are long and uneven; prefetching leaves work queued
    # behind a slow document while other workers idle.
    worker_prefetch_multiplier=1,
    # Ack after completion. A worker killed mid-task (spot reclaim, OOM)
    # must have its work redelivered, not lost.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_track_started=True,
    task_time_limit=3600,
    task_soft_time_limit=3300,
    # PyMuPDF and Tesseract leak modestly; recycle before a memory-capped
    # Fargate task is killed.
    worker_max_tasks_per_child=50,
    task_default_queue="parse.cpu",
    task_routes={
        "ingest.document": {"queue": "parse.cpu"},
        "maintenance.*": {"queue": "maintenance"},
    },
    broker_connection_retry_on_startup=True,
    result_expires=7 * 24 * 3600,
)

_pipeline = None


@worker_process_init.connect
def _init_worker(**_: Any) -> None:
    """Load models once per process, not once per task."""
    global _pipeline
    from src.ingestion import IngestionPipeline
    logger.info("worker_process_initializing", pid=os.getpid())
    _pipeline = IngestionPipeline()
    logger.info("worker_process_ready", pid=os.getpid())


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from src.ingestion import IngestionPipeline
        _pipeline = IngestionPipeline()
    return _pipeline


@app.task(
    name="ingest.document",
    bind=True,
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
)
def ingest_document(self, job_id: str, source_uri: str,
                    ctx_data: dict[str, Any]) -> dict[str, Any]:
    """Parse, embed, and index one document.

    Retries only on transient failures. A corrupt or password-protected
    PDF is terminal — retrying wastes a worker slot and delays the error.
    """
    store = get_job_store()
    ctx = IngestContext(**ctx_data)

    bind_context(job_id=job_id, document_id=ctx.document_id,
                 tenant_id=ctx.tenant_id, attempt=self.request.retries + 1)
    try:
        store.update(job_id, JobState.PARSING, attempts=self.request.retries + 1)

        local_path = _resolve_source(source_uri)
        if local_path is None or not local_path.exists():
            store.update(job_id, JobState.REJECTED, error_code="source_not_found",
                         error_detail=f"could not resolve {source_uri}")
            return {"state": JobState.REJECTED.value}

        pipeline = _get_pipeline()
        store.update(job_id, JobState.EMBEDDING)
        result = pipeline.ingest(local_path, ctx=ctx, save_parse_output=False)

        state = {
            "ready": JobState.READY, "partial": JobState.PARTIAL,
            "deduplicated": JobState.DEDUPLICATED, "failed": JobState.FAILED,
            "rejected": JobState.REJECTED,
        }.get(result.state.value, JobState.FAILED)

        pages = result.parse_result.page_count if result.parse_result else 0
        store.update(job_id, state, chunks_indexed=result.chunks_indexed,
                     pages_total=pages, pages_done=pages, error_detail=result.error)

        logger.info("ingest_task_completed", state=state.value,
                    chunks=result.chunks_indexed)
        return {"state": state.value, "chunks_indexed": result.chunks_indexed}

    except (ConnectionError, TimeoutError):
        # Transient: keep the job non-terminal so the client sees a retry.
        store.update(job_id, JobState.PARSING, error_code="transient_retrying")
        raise
    except Exception as exc:
        logger.exception("ingest_task_failed", error=str(exc))
        store.update(job_id, JobState.FAILED, error_code=type(exc).__name__,
                     error_detail=str(exc)[:500])
        return {"state": JobState.FAILED.value, "error": str(exc)}
    finally:
        clear_context()


@app.task(name="maintenance.ping")
def ping() -> str:
    return "pong"


def _resolve_source(source_uri: str) -> Optional[Path]:
    """Fetch the document to local scratch.

    Workers must not assume shared storage with the API — on Fargate they
    are separate tasks on separate hosts.
    """
    if source_uri.startswith("s3://"):
        return _download_from_s3(source_uri)
    path = Path(source_uri.replace("file://", ""))
    return path if path.exists() else None


def _download_from_s3(uri: str) -> Optional[Path]:
    """Fetch the document from object storage to local scratch.

    Routed through ObjectStore so the worker resolves the same endpoint,
    region and credential chain as the API — MinIO locally, S3 with an
    IAM task role in AWS, no branching in either case.
    """
    try:
        from src.repositories.object_store import ObjectStore, get_object_store

        _, key = ObjectStore.parse_uri(uri)
        scratch = Path(os.getenv("WORK_DIR", "/tmp/work"))
        return get_object_store().download(key, scratch / Path(key).name)

    except Exception as exc:
        logger.exception("s3_download_failed", uri=uri, error=str(exc))
        return None
