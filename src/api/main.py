# -*- coding: utf-8 -*-
"""FastAPI application — the service boundary V1 never had.

Everything the Streamlit prototype did in-process now sits behind HTTP:
authentication has somewhere to happen, API and workers scale
independently, and any client can use the system.

    uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config.settings import settings
from logger.custom_logger import CustomLogger, bind_context, clear_context

logger = CustomLogger().get_logger(__name__)

services: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and open connections once per process.

    Per request would add seconds of model loading to every query. At
    import time would break --reload and make the container fail its
    healthcheck before it could report why.
    """
    logger.info("api_starting", environment=settings.environment)
    try:
        from src.generation import GenerationService
        from src.ingestion.state import get_job_store
        from src.repositories.qdrant_repo import QdrantRepository
        from src.retrieval import RetrievalService

        repository = QdrantRepository()
        retrieval = RetrievalService(repository=repository)
        services.update({
            "repository": repository,
            "retrieval": retrieval,
            "generation": GenerationService(retrieval=retrieval),
            "jobs": get_job_store(),
            "ready": True,
        })
        logger.info("api_ready",
                    embedder=retrieval.embedder.name,
                    reranker=getattr(retrieval.reranker, "name", "none"),
                    generator=services["generation"].provider.name)
    except Exception as exc:
        # Start anyway so /health answers and the failure is visible. A
        # container that exits on startup gives an operator a restart
        # loop and no diagnosis.
        logger.exception("api_startup_failed", error=str(exc))
        services["ready"] = False
        services["startup_error"] = str(exc)

    yield
    logger.info("api_shutting_down")
    services.clear()


app = FastAPI(
    title="Multimodal RAG Platform",
    description="Question answering over FDA prescribing information, with citations.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.is_local else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id to every log line and response. This is the
    seam OpenTelemetry plugs into in Phase 7."""
    request_id = request.headers.get("x-request-id") or f"req_{time.time_ns():x}"
    started = time.perf_counter()
    bind_context(request_id=request_id, path=request.url.path)
    try:
        response = await call_next(request)
    finally:
        clear_context()

    elapsed_ms = (time.perf_counter() - started) * 1000
    response.headers["x-request-id"] = request_id
    response.headers["x-response-time-ms"] = f"{elapsed_ms:.1f}"

    # Health checks fire constantly; logging them buries real traffic.
    if not request.url.path.startswith("/health"):
        logger.info("http_request", method=request.method,
                    path=request.url.path, status=response.status_code,
                    duration_ms=round(elapsed_ms, 1))
    return response


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    """Never leak a stack trace to a client."""
    logger.exception("unhandled_exception", path=request.url.path, error=str(exc))
    return JSONResponse(status_code=500, content={
        "error": "internal_error",
        "detail": "An unexpected error occurred.",
    })


@app.get("/health", tags=["ops"])
async def health() -> dict[str, Any]:
    """Liveness. Answers even when dependencies are down, so the
    orchestrator restarts only genuinely dead containers."""
    return {"status": "ok", "version": app.version}


@app.get("/ready", tags=["ops"])
async def ready() -> JSONResponse:
    """Readiness. Fails while dependencies are unavailable, so the load
    balancer stops routing here instead of serving errors."""
    if not services.get("ready"):
        return JSONResponse(status_code=503, content={
            "status": "not_ready",
            "detail": services.get("startup_error", "services not initialized"),
        })

    checks: dict[str, str] = {}
    try:
        services["repository"].count()
        checks["qdrant"] = "ok"
    except Exception as exc:
        # An empty index is not unhealthy. The collection is created on
        # first ingest, so a freshly deployed task legitimately has none
        # — failing readiness here would keep it out of the load
        # balancer forever.
        if "doesn't exist" in str(exc) or "Not found" in str(exc):
            checks["qdrant"] = "ok"
        else:
            checks["qdrant"] = f"error: {exc}"

    healthy = all(v == "ok" for v in checks.values())
    return JSONResponse(status_code=200 if healthy else 503, content={
        "status": "ready" if healthy else "degraded",
        "checks": checks,
        "embedder": services["retrieval"].embedder.name,
        "reranker": getattr(services["retrieval"].reranker, "name", "none"),
        "generator": services["generation"].provider.name,
    })


from src.api.routers import chat, documents  # noqa: E402

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/", tags=["ops"])
async def root() -> dict[str, str]:
    return {"service": app.title, "version": app.version, "docs": "/docs"}
