# -*- coding: utf-8 -*-
"""src/retrieval/service.py — query -> hybrid search -> rerank -> abstain."""

from __future__ import annotations

import math
import re
import time
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.core.context import UserContext
from src.ingestion.embedder import CachedEmbedder, build_embedder
from src.repositories.qdrant_repo import QdrantRepository

logger = CustomLogger().get_logger(__name__)


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    page_no: int
    content_type: str
    text: str
    score: float
    rerank_score: Optional[float] = None
    section_ref: Optional[str] = None
    title: Optional[str] = None
    image_uri: Optional[str] = None
    table_uri: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def final_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.score

    @property
    def source_label(self) -> str:
        parts = [self.title or self.document_id, f"p. {self.page_no}"]
        if self.section_ref:
            parts.append(f"§ {self.section_ref}")
        return " — ".join(parts)


class RetrievalResult(BaseModel):
    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    abstained: bool = False
    abstain_reason: Optional[str] = None
    candidates_considered: int = 0
    reranked: bool = False
    latency_ms: float = 0.0

    @property
    def top_score(self) -> float:
        return self.chunks[0].final_score if self.chunks else 0.0

    def summary(self) -> str:
        if self.abstained:
            return f"[abstained] {self.abstain_reason} (top={self.top_score:.3f})"
        return (
            f"{len(self.chunks)} chunks from {self.candidates_considered} candidates "
            f"(rerank={self.reranked}, top={self.top_score:.3f}) in {self.latency_ms:.0f}ms"
        )


class Reranker(Protocol):
    name: str
    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


def sigmoid(x: float) -> float:
    """Logit -> probability, overflow-safe."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _identity_activation():
    """An activation that leaves logits untouched (torch is only needed here,
    where the reranker, which requires it, is in use)."""
    import torch

    return torch.nn.Identity()


class CrossEncoderReranker:
    """Scores query and chunk together, unlike independent bi-encoder vectors."""

    def __init__(self, model_name: Optional[str] = None):
        from sentence_transformers import CrossEncoder
        self.name = model_name or settings.reranker_model
        logger.info("reranker_loading", model=self.name)
        self._model = CrossEncoder(self.name)
        logger.info("reranker_ready", model=self.name)

    def rerank(self, query, chunks):
        if not chunks:
            return chunks
        logits = self._logits([(query, c.text) for c in chunks])
        for chunk, logit in zip(chunks, logits):
            chunk.rerank_score = sigmoid(float(logit))
        return sorted(chunks, key=lambda c: c.final_score, reverse=True)

    def _logits(self, pairs):
        """Raw model outputs, whatever the library's default activation.

        CrossEncoder.predict applies the model's own activation by default:
        for bge-reranker-v2-m3 that is already a sigmoid. Applying our
        sigmoid on top squashed every score into ~0.50-0.73 (an unrelated
        pair: 0.000016 -> 0.500004). So the logits are requested explicitly
        and turned into a probability exactly once, here. The keyword is
        `activation_fn` from sentence-transformers 4 and `activation_fct`
        before.
        """
        identity = _identity_activation()
        try:
            return self._model.predict(pairs, activation_fn=identity)
        except TypeError:
            return self._model.predict(pairs, activation_fct=identity)


SECTION_MATCH_BONUS = 0.25

# The fixed sections of FDA prescribing information (and its Highlights).
# Only these are matched: a topic heading such as "1.1 Melanoma" would pull
# every melanoma indication above the dosing answer.
LABEL_SECTIONS = {
    "boxed warning", "recent major changes", "indications and usage",
    "dosage and administration", "dosage forms and strengths", "contraindications",
    "warnings and precautions", "adverse reactions", "drug interactions",
    "use in specific populations", "drug abuse and dependence", "overdosage",
    "description", "clinical pharmacology", "nonclinical toxicology", "non clinical toxicology",
    "clinical studies",
    "how supplied storage and handling", "patient counseling information",
}


def _norm(text: str) -> str:
    return " " + " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split()) + " "


def with_section_match(query: str, ranked: list) -> list:
    """Move up chunks from the section the question names.

    Label questions are often asked by section ("What are the
    contraindications to KEYTRUDA?"), and the cross-encoder does not know
    that a 12-token "4 CONTRAINDICATIONS / None." answers that better than a
    long adverse-reactions passage (0.81 vs 0.97). A chunk whose top-level
    label section (from the label's own contents list, or its Highlights
    part) is named in the question gets SECTION_MATCH_BONUS added for
    ordering only; its rerank score, which abstention uses, is unchanged.
    """
    q = _norm(query)

    def named(chunk) -> bool:
        title = (chunk.metadata or {}).get("section_title")
        if title not in LABEL_SECTIONS:
            return False
        # The exact section name: "an immune-mediated adverse reaction" in
        # passing does not ask for the Adverse Reactions section.
        return _norm(title) in q

    if not any(named(c) for c in ranked):
        return ranked
    return sorted(ranked, key=lambda c: -(c.final_score + (SECTION_MATCH_BONUS if named(c) else 0.0)))


def with_figure_slot(ranked: list, top_k: int, window: int) -> list:
    """The top_k chunks, with room made for the best-ranked figure.

    A figure's chunk is its caption plus OCR text, so a cross-encoder often
    ranks it a few places below text chunks on the same topic, while the
    figure is the only place some answers live (a survival curve's "Number
    at risk", a forest plot's fold changes). When no figure made the top_k
    but one ranks within `window`, it replaces the last selected chunk, so the
    model receives the image. window <= 0 disables this.
    """
    selected = ranked[:top_k]
    if window <= 0 or top_k < 2 or any(c.content_type == "image" for c in selected):
        return selected
    figure = next((c for c in ranked[top_k:window] if c.content_type == "image"), None)
    return selected[:-1] + [figure] if figure is not None else selected


class NoOpReranker:
    """Keeps fusion order. A real degraded mode, not just a test double.

    `name = "none"` is the signal the service checks — not class identity,
    which a subclass could defeat silently.
    """

    name = "none"

    def rerank(self, query, chunks):
        return chunks


def build_reranker(enabled: bool = True) -> Reranker:
    if not enabled:
        return NoOpReranker()
    try:
        return CrossEncoderReranker()
    except Exception as exc:
        logger.warning("reranker_unavailable", error=str(exc),
                       note="serving fused hybrid order; results are not reranked")
        return NoOpReranker()


class RetrievalService:
    """Hybrid retrieval with reranking and abstention."""

    def __init__(self, repository=None, embedder=None, reranker=None,
                 enable_rerank: bool = True, offline: bool = False):
        self.repository = repository or QdrantRepository()
        self.embedder = embedder or build_embedder(offline=offline)
        self.reranker = reranker or build_reranker(enabled=enable_rerank and not offline)

    def search(self, query: str, ctx: UserContext, top_k=None, candidate_limit=None,
               content_types=None, document_ids=None, abstain_threshold=None) -> RetrievalResult:
        started = time.perf_counter()
        top_k = top_k or settings.context_top_k
        candidates = candidate_limit or settings.rerank_top_n
        threshold = abstain_threshold if abstain_threshold is not None else settings.abstain_threshold

        if not query.strip():
            return RetrievalResult(query=query, abstained=True, abstain_reason="empty query")

        dense = self.embedder.embed_query(query)
        sparse = self.embedder.embed_query_sparse(query)

        hits = self.repository.search(
            ctx=ctx, dense_vector=dense, sparse_vector=sparse, limit=candidates,
            content_types=content_types, document_ids=document_ids)

        if not hits:
            elapsed = (time.perf_counter() - started) * 1000
            logger.info("retrieval_empty", latency_ms=round(elapsed, 1))
            return RetrievalResult(query=query, abstained=True,
                                   abstain_reason="no documents matched the access filter",
                                   latency_ms=elapsed)

        chunks = [self._to_chunk(h) for h in hits]

        # Checked by capability, not class identity: a NoOpReranker subclass
        # that does real scoring must not be treated as a no-op, or
        # abstention silently stops running.
        reranked = getattr(self.reranker, "name", "none") != "none"
        chunks = self.reranker.rerank(query, chunks)
        if reranked:
            chunks = with_section_match(query, chunks)
        selected = with_figure_slot(chunks, top_k, settings.figure_slot_window)

        # The best evidence decides abstention, whatever the order.
        top_score = max((c.final_score for c in selected), default=0.0)
        if reranked and top_score < threshold:
            elapsed = (time.perf_counter() - started) * 1000
            logger.info("retrieval_abstained", top_score=round(top_score, 4),
                        threshold=threshold, latency_ms=round(elapsed, 1))
            return RetrievalResult(
                query=query, chunks=selected, abstained=True,
                abstain_reason=(f"best match scored {top_score:.2f}, below the "
                                f"{threshold:.2f} confidence threshold"),
                candidates_considered=len(hits), reranked=reranked, latency_ms=elapsed)

        elapsed = (time.perf_counter() - started) * 1000
        logger.info("retrieval_completed", candidates=len(hits), returned=len(selected),
                    reranked=reranked, top_score=round(top_score, 4),
                    latency_ms=round(elapsed, 1))
        return RetrievalResult(query=query, chunks=selected,
                               candidates_considered=len(hits), reranked=reranked,
                               latency_ms=elapsed)

    @staticmethod
    def _to_chunk(hit: dict) -> RetrievedChunk:
        reserved = {"id", "score", "chunk_id", "document_id", "page_no", "content_type",
                    "text", "section_ref", "title", "image_uri", "table_uri"}
        return RetrievedChunk(
            chunk_id=str(hit.get("chunk_id") or hit.get("id")),
            document_id=str(hit.get("document_id", "unknown")),
            page_no=int(hit.get("page_no", 0)),
            content_type=str(hit.get("content_type", "text")),
            text=str(hit.get("text", "")),
            score=float(hit.get("score", 0.0)),
            section_ref=hit.get("section_ref"),
            title=hit.get("title"),
            image_uri=hit.get("image_uri"),
            table_uri=hit.get("table_uri"),
            metadata={k: v for k, v in hit.items() if k not in reserved})
