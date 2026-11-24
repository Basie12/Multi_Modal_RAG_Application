# -*- coding: utf-8 -*-
"""
src/generation/citations.py

Structured citations, and verification that the model used them.

An answer without verifiable provenance is not usable for drug information.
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

# Markdown list items ("- x", "* x", "• x", "1. x", "2) x") and emphasis.
LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
HEADING = re.compile(r"^\s*#{1,6}\s")
REFERS_BACK = re.compile(r"^\s*(?:this|these|both|all|each|the above)\b", re.I)
EMPHASIS = re.compile(r"\*\*|__|`")

# "The label does not mention X", "the sources cover X but do not address Y":
# a statement about the evidence, not a claim needing a source. Both a
# not-covered verb and a word naming the evidence must appear, so "ELIQUIS
# does not include a reversal agent" is still a claim.
NOT_COVERED = re.compile(
    r"\b(?:do(?:es)?|did)\s*n[o']t\s+(?:contain|mention|address|include|provide|specify|"
    r"cover|discuss|describe|state|say|list|give)\b"
    r"|\b(?:is|are|was|were)\s+not\s+(?:mentioned|addressed|covered|provided|specified|"
    r"described|included|discussed|stated|listed|given)\b"
    r"|\bno (?:information|data|mention|guidance)\b",
    re.I,
)
# A sentence about what the evidence covers ("The sources only address
# dosing for oncology indications [1-3]") describes the retrieval, not the
# drug; it is neither a claim nor support for one.
ABOUT_THE_SOURCES = re.compile(
    r"^(?:but |however,? )?(?:the |these |all )?(?:provided |available |retrieved |numbered )?"
    r"(?:sources?|labels?|documents?|excerpts?|context)\b[^.]*?\b(?:only |mainly |primarily )?"
    r"(?:cover|address|discuss|describe|focus|relate|deal|include|contain)(?:e?s)?\b",
    re.I,
)
# "The trials referenced in the sources are KEYNOTE-966 [1], ..." also
# describes the evidence, wherever the sentence starts.
IN_THE_SOURCES = re.compile(
    r"\b(?:referenced|mentioned|listed|covered|discussed|included|described|cited)\s+(?:in|by)\s+"
    r"the\s+(?:provided\s+|available\s+|numbered\s+|retrieved\s+)?(?:sources?|labels?|excerpts?|documents?)\b",
    re.I,
)
# An explicit "I can't answer this", wherever it sits in the answer.
DECLINES = re.compile(
    r"\b(?:cannot|can't|can not|unable to|not able to)\s+(?:be\s+)?"
    r"(?:answer(?:ed)?|determine(?:d)?|confirm(?:ed)?|provide (?:an? )?answer)\b"
    r"|\bno information\b|\bdo(?:es)?\s*n[o']t\s+contain\b",
    re.I,
)
TABLE_ROW = re.compile(r"^\s*\|")
TABLE_RULE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
NEGATION = re.compile(r"\b(?:no|not|none|neither|nor)\b|n't\b", re.I)
EVIDENCE_NOUN = re.compile(
    r"\b(?:labels?|sources?|documents?|excerpts?|context|prescribing information|"
    r"provided (?:information|text|material))\b",
    re.I,
)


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
    declines: bool = False
    """The answer explicitly declines ("cannot answer", "no information")."""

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
    def is_refusal(self) -> bool:
        """The model declined: the answer makes no factual claim (it may
        still cite sources while saying what they do cover), or it cites
        nothing and says it cannot answer. A refusal can wrap its "no" in
        sentences no wording list anticipates ("A review of the full
        prescribing information would be needed"); with no citation, they
        support nothing, so they do not turn it into an answer."""
        return self.total_sentences == 0 or (self.declines and not self.cited_markers)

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
        # pointers elsewhere, not claims: "You would need to consult Section 4 ..."
        "you would need to", "you may need to", "you will need to", "please consult",
        "please refer", "consult the", "refer to the",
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
    if any(marker in lowered for marker in refusal_markers):
        return False
    # "No hazard ratio ... appears in the sources": a gap in the evidence.
    return not (EVIDENCE_NOUN.search(stripped) and (NOT_COVERED.search(stripped) or NEGATION.search(stripped)))


def _claims(answer: str) -> list[tuple[str, bool]]:
    """The answer as (claim, covered_by_its_block) pairs.

    Paragraphs are split into sentences. A markdown list or table, with the
    line introducing it ("The recommended doses are:"), is one block: models
    cite a list once, on the lead-in, on any item or on a marker-only line
    right after it, and that citation covers every item. Without this a
    numbered list ("1. Melanoma ...") was split at each number and every
    item but one counted as uncited. Items separated by blank lines stay one
    list, and a heading that carries a citation ("### Subgroups [1]:") is a
    lead-in; other headings are layout, not claims.
    """
    lines = []
    for line in EMPHASIS.sub("", answer).splitlines():
        if HEADING.match(line):
            if not CITATION_MARKER.search(line):
                continue
            line = HEADING.sub("", line)
        if TABLE_RULE.match(line) and "|" in line:
            continue                                   # |---|---|
        lines.append(line)

    def is_item(line: str) -> bool:
        return bool(LIST_ITEM.match(line) or TABLE_ROW.match(line))

    blocks: list[tuple[str, list[str]]] = []        # ("list" | "text" | "break", lines)
    for line in lines:
        if not line.strip():
            blocks.append(("break", []))
            continue
        if is_item(line):
            # Back up over blank lines: to the same list (items spaced out),
            # or to the lead-in ("The doses are:") that introduces it.
            breaks = 0
            while blocks and blocks[-1][0] == "break":
                blocks.pop()
                breaks += 1
            if blocks and blocks[-1][0] == "list":
                blocks[-1][1].append(line)
                continue
            lead = []
            if blocks and blocks[-1][0] == "text" and blocks[-1][1][-1].rstrip().endswith(":"):
                lead = [blocks[-1][1].pop()]
                if not blocks[-1][1]:
                    blocks.pop()
            elif breaks:
                blocks.append(("break", []))
            blocks.append(("list", lead + [line]))
        elif blocks and blocks[-1][0] == "list" and line.startswith((" ", "\t")):
            blocks[-1][1][-1] += " " + line.strip()  # wrapped list item
        elif blocks and blocks[-1][0] == "text":
            blocks[-1][1].append(line)
        else:
            blocks.append(("text", [line]))

    claims: list[tuple[str, bool]] = []
    for i, (kind, block) in enumerate(blocks):
        if kind == "list":
            following = next((b for b in blocks[i + 1:] if b[0] != "break"), None)
            # Cited right after the list: a marker-only line, or a next
            # sentence that refers back to it ("This difference ... [1].").
            first = (SENTENCE_SPLIT.split(" ".join(following[1]))[0]
                     if following is not None and following[0] == "text" else "")
            trailing = bool(CITATION_MARKER.search(first)) and (
                not _is_factual(CITATION_MARKER.sub("", first)) or REFERS_BACK.match(first) is not None
            )
            covered = bool(CITATION_MARKER.search("\n".join(block)) or trailing)
            for line in block:
                text = LIST_ITEM.sub("", line).strip()
                if TABLE_ROW.match(line):
                    text = " ".join(c.strip() for c in line.strip().strip("|").split("|") if c.strip())
                if text:
                    claims.append((text, covered))
        elif kind == "text":
            paragraph = " ".join(ln.strip() for ln in block)
            claims += [(s, False) for s in SENTENCE_SPLIT.split(paragraph) if s.strip()]
    return claims


def verify(answer: str, citations: list[Citation]) -> CitationReport:
    """Check the answer's markers against the available sources."""
    valid = {c.marker for c in citations}
    used = parse_markers(answer)

    hallucinated = [m for m in used if m not in valid]

    # A claim carrying a citation (or in a cited list) always counts, and is
    # never tested for refusal wording — otherwise a sentence that cites a
    # source AND notes a gap ("... [1] — but no clause specifies X") is
    # discarded.
    factual, uncited = [], []
    for claim, covered in _claims(answer.strip()):
        bare = CITATION_MARKER.sub("", claim).strip()
        if ABOUT_THE_SOURCES.match(bare) or IN_THE_SOURCES.search(bare):
            continue
        if covered or CITATION_MARKER.search(claim):
            factual.append(claim)
        elif _is_factual(claim):
            factual.append(claim)
            uncited.append(claim)

    return CitationReport(
        citations=[c for c in citations if c.marker in used],
        cited_markers=used,
        uncited_sentences=uncited,
        hallucinated_markers=hallucinated,
        total_sentences=len(factual),
        declines=bool(DECLINES.search(answer)),
    )


def render_sources(citations: list[Citation]) -> str:
    """Human-readable source list to append to an answer."""
    if not citations:
        return ""
    lines = ["", "Sources:"]
    lines += [f"  [{c.marker}] {c.label}" for c in citations]
    return "\n".join(lines)
