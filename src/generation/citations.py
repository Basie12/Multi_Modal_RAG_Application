# -*- coding: utf-8 -*-
"""
src/generation/citations.py

Structured citations, and verification that the model used them.

An answer without verifiable provenance is not usable for contract work.
The model is instructed to cite sources as [1], [2]; this module maps
those markers back to chunks, and flags claims that carry none.

`coverage` and `hallucinated_markers` here are the runtime counterparts of
the citation-correctness and citation-coverage metrics in the evaluation
plan — the same signal, measured live instead of offline.
"""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

from src.retrieval.service import RetrievedChunk

# [1] or [1, 3] or [1][2]
CITATION_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# Sentence split that tolerates "Section 7.3.2." and "60 days."
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


class Citation(BaseModel):
    """A source the answer drew on."""

    marker: int
    chunk_id: str
    document_id: str
    page_no: int
    content_type: str
    section_ref: Optional[str] = None
    title: Optional[str] = None
    snippet: str = ""
    score: float = 0.0
    image_uri: Optional[str] = None

    @property
    def label(self) -> str:
        parts = [self.title or self.document_id, f"p. {self.page_no}"]
        if self.section_ref:
            parts.append(f"§ {self.section_ref}")
        return " — ".join(parts)


class CitationReport(BaseModel):
    """How well the answer is grounded in what was retrieved."""

    citations: list[Citation] = Field(default_factory=list)
    cited_markers: list[int] = Field(default_factory=list)
    uncited_sentences: list[str] = Field(default_factory=list)
    hallucinated_markers: list[int] = Field(default_factory=list)
    total_sentences: int = 0

    @property
    def coverage(self) -> float:
        """Share of factual sentences carrying a citation."""
        if not self.total_sentences:
            # A pure refusal makes no factual claim, so nothing is
            # uncited. Scoring that 0.0 penalised honest abstention.
            return 1.0
        cited = self.total_sentences - len(self.uncited_sentences)
        return cited / self.total_sentences

    @property
    def is_grounded(self) -> bool:
        """No invented markers, and most claims attributed."""
        return not self.hallucinated_markers and self.coverage >= 0.8

    def summary(self) -> str:
        out = f"{len(self.citations)} sources, coverage {self.coverage:.0%}"
        if self.hallucinated_markers:
            out += f", INVALID markers {self.hallucinated_markers}"
        if self.uncited_sentences:
            out += f", {len(self.uncited_sentences)} uncited claim(s)"
        return out


def build_citations(chunks: list[RetrievedChunk], snippet_chars: int = 240) -> list[Citation]:
    """Number the evidence. Marker N maps to chunks[N-1]."""
    return [
        Citation(
            marker=i,
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            page_no=c.page_no,
            content_type=c.content_type,
            section_ref=c.section_ref,
            title=c.title,
            snippet=c.text[:snippet_chars].strip(),
            score=c.final_score,
            image_uri=c.image_uri,
        )
        for i, c in enumerate(chunks, start=1)
    ]


def parse_markers(text: str) -> list[int]:
    """Every citation number appearing in the answer, in order."""
    found: list[int] = []
    for match in CITATION_MARKER.finditer(text):
        for part in match.group(1).split(","):
            value = int(part.strip())
            if value not in found:
                found.append(value)
    return found


def _is_factual(sentence: str) -> bool:
    """Skip hedges and framing that do not need a source."""
    stripped = sentence.strip()
    if len(stripped) < 25:
        return False
    lowered = stripped.lower()
    non_factual_openers = (
        "i don't", "i do not", "i cannot", "i can't",
        "the documents do not", "the documents don't",
        "the sources do not", "the sources don't",
        "the provided sources", "no information", "based on the",
        "in summary", "to summarize", "note that", "however,",
    )
    if lowered.startswith(non_factual_openers):
        return False

    # A refusal is not a factual claim, so it needs no citation. Scoring
    # it as uncited penalizes exactly the behaviour the abstention path
    # exists to produce.
    refusal_markers = (
        "do not contain", "don't contain", "is not present",
        "are not present", "not specified in", "not found in",
        "does not specify", "cannot be determined",
    )
    return not any(marker in lowered for marker in refusal_markers)


def verify(answer: str, citations: list[Citation]) -> CitationReport:
    """Check the answer's markers against the available sources."""
    valid = {c.marker for c in citations}
    used = parse_markers(answer)

    hallucinated = [m for m in used if m not in valid]

    sentences = [s for s in SENTENCE_SPLIT.split(answer.strip()) if s.strip()]
    # A sentence carrying a citation always counts, and is never tested
    # for refusal wording — otherwise a sentence that cites a source AND
    # notes a gap ("... [1] — but no clause specifies X") is discarded.
    factual, uncited = [], []
    for sentence in sentences:
        if CITATION_MARKER.search(sentence):
            factual.append(sentence)
        elif _is_factual(sentence):
            factual.append(sentence)
            uncited.append(sentence)

    return CitationReport(
        citations=[c for c in citations if c.marker in used],
        cited_markers=used,
        uncited_sentences=uncited,
        hallucinated_markers=hallucinated,
        total_sentences=len(factual),
    )


def render_sources(citations: list[Citation]) -> str:
    """Human-readable source list to append to an answer."""
    if not citations:
        return ""
    lines = ["", "Sources:"]
    lines += [f"  [{c.marker}] {c.label}" for c in citations]
    return "\n".join(lines)
