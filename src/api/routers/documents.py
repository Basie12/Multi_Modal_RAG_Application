# -*- coding: utf-8 -*-
"""Upload and ingestion status.

Upload returns 202 with a job id rather than blocking. A 500-page
contract takes minutes to parse; holding an HTTP connection for that is
what made V1 unusable beyond a demo.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.api.deps import get_jobs, get_services, get_user_context
from src.core.context import IngestContext, UserContext
from src.ingestion.state import JobRecord, JobState

logger = CustomLogger().get_logger(__name__)

router = APIRouter(prefix="/v1/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 200 * 1024 * 1024


class IngestAccepted(BaseModel):
    job_id: str
    document_id: str
    version_id: str
    state: str
    status_url: str


@router.post("", status_code=status.HTTP_202_ACCEPTED,
             response_model=IngestAccepted, summary="Upload a document")
async def upload_document(
    file: UploadFile = File(...),
    workspace_id: Optional[str] = None,
    ctx: UserContext = Depends(get_user_context),
    jobs=Depends(get_jobs),
) -> IngestAccepted:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    workspace = workspace_id or (ctx.workspace_ids[0] if ctx.workspace_ids else None)
    if not workspace:
        raise HTTPException(status_code=400, detail="No workspace in scope")

    document_id = Path(file.filename).stem
    version_id = f"{document_id}_{uuid.uuid4().hex[:8]}"
    job_id = str(uuid.uuid4())

    # Local scratch for now. Phase 3 replaces this with a presigned S3
    # PUT so bytes never transit the API pods.
    # /tmp, not the project data dir: the container runs as a non-root
    # user and /app is root-owned. Phase 3 replaces this entirely with a
    # presigned S3 PUT, at which point the API never touches the bytes.
    import os
    scratch = Path(os.getenv("WORK_DIR", "/tmp/work")) / "uploads" / ctx.tenant_id
    scratch.mkdir(parents=True, exist_ok=True)
    target = scratch / f"{version_id}.pdf"

    written = 0
    with open(target, "wb") as handle:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                handle.close()
                target.unlink(missing_ok=True)
                raise HTTPException(status_code=413,
                                    detail=f"File exceeds {MAX_UPLOAD_BYTES // 1048576}MB")
            handle.write(chunk)

    ingest_ctx = IngestContext(
        tenant_id=ctx.tenant_id, workspace_id=workspace,
        document_id=document_id, version_id=version_id, uploaded_by=ctx.user_id,
    )

    jobs.put(JobRecord(
        job_id=job_id, tenant_id=ctx.tenant_id, document_id=document_id,
        version_id=version_id, state=JobState.UPLOADED,
        progress_pct=JobState.UPLOADED.progress_hint,
    ))

    _enqueue(job_id, str(target), ingest_ctx)
    logger.info("document_accepted", job_id=job_id,
                document_id=document_id, bytes=written)

    return IngestAccepted(
        job_id=job_id, document_id=document_id, version_id=version_id,
        state=JobState.UPLOADED.value,
        status_url=f"/v1/documents/jobs/{job_id}",
    )


def _enqueue(job_id: str, source: str, ctx: IngestContext) -> None:
    """Hand the job to a worker, or run inline if no broker is reachable.

    The inline fallback keeps single-process development working. It is
    explicitly not the production path — it blocks, which is what the
    queue exists to prevent.
    """
    from src.workers.app import ingest_document
    try:
        ingest_document.apply_async(args=[job_id, source, ctx.model_dump()],
                                    queue="parse.cpu")
        logger.info("job_enqueued", job_id=job_id, queue="parse.cpu")
    except Exception as exc:
        logger.warning("enqueue_failed_running_inline", job_id=job_id,
                       error=str(exc), note="development only; this blocks")
        ingest_document(job_id, source, ctx.model_dump())


@router.get("/jobs/{job_id}", response_model=JobRecord, summary="Job status")
async def job_status(
    job_id: str,
    ctx: UserContext = Depends(get_user_context),
    jobs=Depends(get_jobs),
) -> JobRecord:
    record = jobs.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    # Another tenant's job id must look identical to one that does not
    # exist — a 403 would confirm the id is real.
    if record.tenant_id != ctx.tenant_id:
        raise HTTPException(status_code=404, detail="Job not found")
    return record


@router.get("", summary="Indexed chunk count for the caller's scope")
async def list_documents(
    ctx: UserContext = Depends(get_user_context),
    services: dict = Depends(get_services),
) -> dict[str, Any]:
    return {
        "tenant_id": ctx.tenant_id,
        "workspace_ids": ctx.workspace_ids,
        "indexed_chunks": services["repository"].count(ctx),
    }
