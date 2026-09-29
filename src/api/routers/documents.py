# -*- coding: utf-8 -*-
"""
src/api/routers/documents.py

Upload and ingestion status.

Two upload paths, both landing bytes in object storage rather than on the
API task's local disk:

  POST /v1/documents            streams the body through to S3. Simple,
                                works with curl, fine up to ~100MB.
  POST /v1/documents/upload-url presigned PUT — the client uploads
        + /commit               directly to S3 and the bytes never touch
                                an API pod at all.

The local-disk version this replaces worked in docker compose only
because a shared volume hid the problem. On Fargate the API and the
worker are separate tasks on separate hosts, so a file written to local
disk is invisible to whichever process has to parse it.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from logger.custom_logger import CustomLogger
from src.api.deps import get_jobs, get_services, get_user_context
from src.core.context import IngestContext, UserContext
from src.ingestion.state import JobRecord, JobState
from src.repositories.object_store import get_object_store

logger = CustomLogger().get_logger(__name__)

router = APIRouter(prefix="/v1/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
PRESIGN_TTL_SECONDS = 900


class IngestAccepted(BaseModel):
    job_id: str
    document_id: str
    version_id: str
    state: str
    status_url: str
    source_uri: Optional[str] = None
    deduplicated: bool = False


class UploadTicket(BaseModel):
    """What the client needs to upload directly to object storage."""

    upload_url: str
    source_uri: str
    document_id: str
    version_id: str
    expires_in: int
    commit_url: str


class CommitRequest(BaseModel):
    source_uri: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    version_id: str = Field(min_length=1)


# ------------------------------------------------------------
# Direct upload
# ------------------------------------------------------------


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestAccepted,
    summary="Upload a document for ingestion",
)
async def upload_document(
    file: UploadFile = File(...),
    workspace_id: Optional[str] = None,
    ctx: UserContext = Depends(get_user_context),
    jobs=Depends(get_jobs),
) -> IngestAccepted:
    """Accept a PDF, store it, and queue it. Returns immediately."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported",
        )

    workspace = workspace_id or (ctx.workspace_ids[0] if ctx.workspace_ids else None)
    if not workspace:
        raise HTTPException(status_code=400, detail="No workspace in scope")

    store = get_object_store()

    try:
        stored = store.put_stream(
            file.file,
            tenant_id=ctx.tenant_id,
            suffix=".pdf",
            max_bytes=MAX_UPLOAD_BYTES,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("upload_storage_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document storage is unavailable",
        ) from exc

    document_id = Path(file.filename).stem
    # Version id carries the content hash, so a re-upload of identical
    # bytes produces the same version rather than a new one.
    version_id = f"{document_id}_{stored.sha256[:12]}"
    job_id = str(uuid.uuid4())

    _create_and_enqueue(
        jobs=jobs,
        job_id=job_id,
        ctx=ctx,
        workspace=workspace,
        document_id=document_id,
        version_id=version_id,
        source_uri=stored.uri,
    )

    logger.info(
        "document_accepted",
        job_id=job_id,
        document_id=document_id,
        bytes=stored.size_bytes,
        sha256=stored.sha256[:12],
    )

    return IngestAccepted(
        job_id=job_id,
        document_id=document_id,
        version_id=version_id,
        state=JobState.UPLOADED.value,
        status_url=f"/v1/documents/jobs/{job_id}",
        source_uri=stored.uri,
    )


# ------------------------------------------------------------
# Presigned upload
# ------------------------------------------------------------


@router.post(
    "/upload-url",
    response_model=UploadTicket,
    summary="Get a presigned URL to upload directly to storage",
)
async def create_upload_url(
    filename: str,
    workspace_id: Optional[str] = None,
    ctx: UserContext = Depends(get_user_context),
) -> UploadTicket:
    """Issue a short-lived PUT URL.

    For large documents this is the right path: a 500MB upload would
    otherwise occupy an API task for the duration of the transfer, which
    is exactly the blocking behaviour the async design exists to avoid.
    """
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    workspace = workspace_id or (ctx.workspace_ids[0] if ctx.workspace_ids else None)
    if not workspace:
        raise HTTPException(status_code=400, detail="No workspace in scope")

    document_id = Path(filename).stem
    version_id = f"{document_id}_{uuid.uuid4().hex[:12]}"

    # Key hint is scoped to the tenant inside presign_upload, so a client
    # cannot steer the object into another tenant's prefix.
    ticket = get_object_store().presign_upload(
        tenant_id=ctx.tenant_id,
        key_hint=f"{version_id}.pdf",
        expires_in=PRESIGN_TTL_SECONDS,
    )

    logger.info("upload_url_issued", document_id=document_id, version_id=version_id)

    return UploadTicket(
        upload_url=ticket.url,
        source_uri=ticket.uri,
        document_id=document_id,
        version_id=version_id,
        expires_in=ticket.expires_in,
        commit_url="/v1/documents/commit",
    )


@router.post(
    "/commit",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestAccepted,
    summary="Queue a document uploaded via presigned URL",
)
async def commit_upload(
    request: CommitRequest,
    workspace_id: Optional[str] = None,
    ctx: UserContext = Depends(get_user_context),
    jobs=Depends(get_jobs),
) -> IngestAccepted:
    """Confirm the upload landed, then enqueue it."""
    store = get_object_store()

    try:
        bucket, key = store.parse_uri(request.source_uri)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # The client supplies the URI, so it must be re-checked against the
    # caller's tenant. Without this, a commit could point at another
    # tenant's object and have it ingested into this tenant's index.
    if not key.startswith(f"{ctx.tenant_id}/"):
        logger.warning(
            "commit_rejected_cross_tenant", tenant_id=ctx.tenant_id, key=key
        )
        raise HTTPException(status_code=404, detail="Object not found")

    if not store.exists(key):
        raise HTTPException(
            status_code=404,
            detail="No object at that URI — was the upload completed?",
        )

    workspace = workspace_id or (ctx.workspace_ids[0] if ctx.workspace_ids else None)
    if not workspace:
        raise HTTPException(status_code=400, detail="No workspace in scope")

    job_id = str(uuid.uuid4())
    _create_and_enqueue(
        jobs=jobs,
        job_id=job_id,
        ctx=ctx,
        workspace=workspace,
        document_id=request.document_id,
        version_id=request.version_id,
        source_uri=request.source_uri,
    )

    logger.info("upload_committed", job_id=job_id, document_id=request.document_id)

    return IngestAccepted(
        job_id=job_id,
        document_id=request.document_id,
        version_id=request.version_id,
        state=JobState.UPLOADED.value,
        status_url=f"/v1/documents/jobs/{job_id}",
        source_uri=request.source_uri,
    )


# ------------------------------------------------------------
# Shared
# ------------------------------------------------------------


def _create_and_enqueue(
    jobs,
    job_id: str,
    ctx: UserContext,
    workspace: str,
    document_id: str,
    version_id: str,
    source_uri: str,
) -> None:
    """Write the job record, then hand it to a worker."""
    jobs.put(
        JobRecord(
            job_id=job_id,
            tenant_id=ctx.tenant_id,
            document_id=document_id,
            version_id=version_id,
            state=JobState.UPLOADED,
            progress_pct=JobState.UPLOADED.progress_hint,
        )
    )

    ingest_ctx = IngestContext(
        tenant_id=ctx.tenant_id,
        workspace_id=workspace,
        document_id=document_id,
        version_id=version_id,
        uploaded_by=ctx.user_id,
    )

    from src.workers.app import ingest_document

    try:
        ingest_document.apply_async(
            args=[job_id, source_uri, ingest_ctx.model_dump()], queue="parse.cpu"
        )
        logger.info("job_enqueued", job_id=job_id, queue="parse.cpu")
    except Exception as exc:
        # No broker reachable. Running inline keeps single-process
        # development working; it blocks the event loop, which is
        # precisely what the queue exists to prevent, so it is never the
        # production path.
        logger.warning(
            "enqueue_failed_running_inline",
            job_id=job_id,
            error=str(exc),
            note="development only; this blocks",
        )
        ingest_document(job_id, source_uri, ingest_ctx.model_dump())


# ------------------------------------------------------------
# Status
# ------------------------------------------------------------


@router.get(
    "/jobs/{job_id}", response_model=JobRecord, summary="Ingestion job status"
)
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
