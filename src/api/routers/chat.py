# -*- coding: utf-8 -*-
"""Question answering over the indexed corpus.

Two shapes: a JSON response, and SSE for the UI. Both go through the same
GenerationService, so abstention and citation verification behave
identically either way.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Optional

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from logger.custom_logger import CustomLogger
from src.api.deps import get_generation, get_retrieval, get_user_context
from src.core.context import UserContext
from src.generation.context_builder import MAX_IMAGE_BYTES
from src.repositories.object_store import read_artifact

logger = CustomLogger().get_logger(__name__)

router = APIRouter(prefix="/v1/chat", tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    include_images: bool = True
    document_ids: Optional[list[str]] = None


class CitationOut(BaseModel):
    marker: int
    document_id: str
    page_no: int
    section_ref: Optional[str] = None
    content_type: str
    snippet: str
    score: float
    image_b64: Optional[str] = None
    """A cited figure's PNG, base64, so the UI can show it next to the answer."""


class ChatResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    abstain_reason: Optional[str] = None
    citations: list[CitationOut]
    citation_coverage: float = 0.0
    grounded: bool = False
    model: str
    retrieval_ms: float
    generation_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    degraded: list[str] = Field(default_factory=list)


def _figures(citations, include_images: bool) -> dict[int, str]:
    """Cited figures' PNGs by marker (S3 reads, so run off the event loop)."""
    if not include_images:
        return {}
    found = {}
    for c in citations:
        if c.content_type == "image" and c.image_uri:
            data = _figure_b64(c.image_uri)
            if data:
                found[c.marker] = data
    return found


def _figure_b64(uri: str) -> Optional[str]:
    """The figure's bytes, or None (the UI then shows only its caption)."""
    try:
        data = read_artifact(uri)
    except Exception as exc:
        logger.warning("figure_unavailable", image_uri=uri, error=str(exc))
        return None
    return base64.b64encode(data).decode("ascii") if len(data) <= MAX_IMAGE_BYTES else None


@router.post("", response_model=ChatResponse, summary="Ask a question")
async def ask(
    request: ChatRequest,
    ctx: UserContext = Depends(get_user_context),
    generation=Depends(get_generation),
) -> ChatResponse:
    """An abstention is a successful response, not an error — declining to
    answer is correct when evidence is weak, and a 4xx would tell the
    client something went wrong."""
    # Retrieval, reranking and the LLM call block for seconds. Run them in the
    # thread pool so one question does not freeze the event loop (and with it
    # /ready, which the load balancer polls) for every other request.
    answer = await run_in_threadpool(
        generation.answer, request.question, ctx,
        top_k=request.top_k, include_images=request.include_images,
        document_ids=request.document_ids,
    )
    figures = await run_in_threadpool(_figures, answer.citations, request.include_images)
    report = answer.citation_report
    return ChatResponse(
        question=answer.question,
        answer=answer.text,
        abstained=answer.abstained,
        abstain_reason=answer.abstain_reason,
        citations=[
            CitationOut(
                marker=c.marker, document_id=c.document_id, page_no=c.page_no,
                section_ref=c.section_ref, content_type=c.content_type,
                snippet=c.snippet, score=c.score,
                image_b64=figures.get(c.marker),
            ) for c in answer.citations
        ],
        citation_coverage=report.coverage if report else 0.0,
        grounded=answer.is_grounded,
        model=answer.model,
        retrieval_ms=round(answer.retrieval_ms, 1),
        generation_ms=round(answer.generation_ms, 1),
        prompt_tokens=answer.prompt_tokens,
        completion_tokens=answer.completion_tokens,
        degraded=answer.degraded,
    )


@router.post("/stream", summary="Ask with streamed stage progress")
async def ask_streaming(
    request: ChatRequest,
    ctx: UserContext = Depends(get_user_context),
    generation=Depends(get_generation),
) -> EventSourceResponse:
    """Retrieval and reranking take seconds before the model is called.
    Without stage events the user sees a spinner and no sign of life."""

    async def events():
        try:
            yield {"event": "stage", "data": json.dumps({"stage": "retrieving"})}
            answer = await run_in_threadpool(
                generation.answer, request.question, ctx,
                top_k=request.top_k, include_images=request.include_images,
                document_ids=request.document_ids,
            )
            yield {"event": "citations", "data": json.dumps([
                {"marker": c.marker, "document_id": c.document_id,
                 "page_no": c.page_no, "section_ref": c.section_ref}
                for c in answer.citations
            ])}
            yield {"event": "answer", "data": json.dumps({"text": answer.text})}
            yield {"event": "done", "data": json.dumps({
                "abstained": answer.abstained, "grounded": answer.is_grounded,
                "model": answer.model, "total_ms": round(answer.total_ms, 1),
            })}
        except Exception as exc:
            logger.exception("stream_failed", error=str(exc))
            yield {"event": "error", "data": json.dumps({"detail": str(exc)})}

    return EventSourceResponse(events())


@router.post("/search", summary="Retrieval only, no generation")
async def search(
    request: ChatRequest,
    ctx: UserContext = Depends(get_user_context),
    retrieval=Depends(get_retrieval),
) -> dict[str, Any]:
    """Evidence without an answer. For debugging retrieval, and for eval
    runs that should not pay for generation."""
    result = await run_in_threadpool(
        retrieval.search,
        request.question, ctx,
        top_k=request.top_k, document_ids=request.document_ids,
    )
    return {
        "query": result.query,
        "abstained": result.abstained,
        "abstain_reason": result.abstain_reason,
        "reranked": result.reranked,
        "candidates_considered": result.candidates_considered,
        "latency_ms": round(result.latency_ms, 1),
        "chunks": [
            {
                "chunk_id": c.chunk_id, "document_id": c.document_id,
                "page_no": c.page_no, "section_ref": c.section_ref,
                "content_type": c.content_type,
                "score": round(c.final_score, 4), "text": c.text[:300],
            } for c in result.chunks
        ],
    }
