"""
evaluation/calibration.py

Calibrating ABSTAIN_THRESHOLD from measured reranker scores.

RetrievalService refuses to answer when the top rerank score is below the
threshold. The right value depends on the corpus and the reranker, so it is
chosen from the golden set rather than guessed:

    python -m evaluation.runner calibrate --qdrant-path ./data/qdrant

Selection rule: the highest threshold that never refuses an answerable
question whose evidence reached the model's context. Abstention runs before
generation, so a false refusal there throws away evidence the model already
had; questions it cannot catch (unanswerable ones that still score like real
answers) are left to the model, which is told to refuse when the sources are
silent. Retrieval-stage abstention is the cheap first filter, not the only one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Optional


@dataclass
class ScoreRow:
    """One golden question's top rerank score and what retrieval found."""

    item_id: str
    unanswerable: bool
    top_score: float
    evidence_in_context: bool = False
    """Answerable only: a relevant page was among the chunks passed to the model."""


@dataclass
class SweepPoint:
    threshold: float
    unanswerable_caught: int
    answerable_refused: int
    refused_with_evidence: int
    """Answerable questions refused although their evidence was in context."""


def score_rows(retrieval, golden, ctx, top_k: Optional[int] = None) -> list[ScoreRow]:
    """Run every golden question with abstention disabled and record scores."""
    rows = []
    for item in golden:
        result = retrieval.search(item.question, ctx, top_k=top_k, abstain_threshold=0.0)
        pages = item.expected_source.relevant_pages
        doc = item.expected_source.document_id
        found = any(
            c.page_no in pages and (doc is None or c.document_id == doc)
            for c in result.chunks
        )
        rows.append(ScoreRow(item.id, item.unanswerable, result.top_score,
                             evidence_in_context=found and not item.unanswerable))
    return rows


def sweep(rows: list[ScoreRow], thresholds: Iterable[float]) -> list[SweepPoint]:
    """What each threshold would do: abstain when top_score < threshold."""
    points = []
    for t in thresholds:
        refused = [r for r in rows if not r.unanswerable and r.top_score < t]
        points.append(SweepPoint(
            threshold=round(t, 4),
            unanswerable_caught=sum(r.unanswerable and r.top_score < t for r in rows),
            answerable_refused=len(refused),
            refused_with_evidence=sum(r.evidence_in_context for r in refused),
        ))
    return points


def suggest_threshold(rows: list[ScoreRow]) -> float:
    """Highest threshold that refuses no answerable question with its evidence
    in context, placed halfway into the gap below that question's score and
    rounded to two decimals (kept inside the gap)."""
    protected = [r.top_score for r in rows if r.evidence_in_context]
    if not protected:
        raise ValueError("no answerable question had its evidence in context")
    floor = min(protected)
    below = [r.top_score for r in rows if r.top_score < floor]
    if not below:
        return max(0.0, round(floor - 0.01, 2))
    ceiling = max(below)
    t = round((ceiling + floor) / 2, 2)
    if not ceiling < t < floor:            # rounding left the gap: use the exact midpoint
        t = (ceiling + floor) / 2
    return t


def auc(rows: list[ScoreRow]) -> float:
    """Probability an answerable question outscores an unanswerable one.

    1.0 = a threshold can separate them perfectly; 0.5 = the score is noise.
    """
    pos = [r.top_score for r in rows if not r.unanswerable]
    neg = [r.top_score for r in rows if r.unanswerable]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def report(rows: list[ScoreRow], current: float) -> dict:
    """Everything the CLI prints and saves."""
    suggested = suggest_threshold(rows)
    candidates = sorted({current, suggested, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75})
    return {
        "n": len(rows),
        "unanswerable": sum(r.unanswerable for r in rows),
        "auc": round(auc(rows), 3),
        "current_threshold": current,
        "suggested_threshold": suggested,
        "sweep": [asdict(p) for p in sweep(rows, candidates)],
        "rows": [asdict(r) for r in sorted(rows, key=lambda r: r.top_score)],
    }
