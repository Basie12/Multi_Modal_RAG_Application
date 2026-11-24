# -*- coding: utf-8 -*-
"""
evaluation/metrics.py

Retrieval and answer-quality metrics.

One design decision drives everything here: **relevance is matched at
page level by default, not chunk level.**

Chunk IDs are a function of the chunking config. Change chunk size,
overlap, or the split strategy and every ID changes, which makes a golden
set keyed on chunk IDs worthless for exactly the comparison it exists to
support. Page numbers are stable across every config you would want to
compare. Chunk-level matching is available as a stricter mode when the
chunking config is held fixed.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Iterable, Optional

from pydantic import BaseModel, Field


class ExpectedSource(BaseModel):
    """Where the answer actually lives."""

    document_id: Optional[str] = None
    page_no: Optional[int] = None
    pages: list[int] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)

    @property
    def relevant_pages(self) -> set[int]:
        out = set(self.pages)
        if self.page_no is not None:
            out.add(self.page_no)
        return out


class GoldenItem(BaseModel):
    """One evaluation question."""

    id: str
    question: str
    expected_source: ExpectedSource = Field(default_factory=ExpectedSource)
    expected_answer: str = ""
    answer_type: str = "extractive"  # extractive | aggregative | comparative | multi_hop
    content_type: str = "text"       # text | table | image | cross_document
    difficulty: str = "medium"
    unanswerable: bool = False
    """True for questions with no supporting evidence in the corpus.

    Roughly 15% of a golden set should be unanswerable. Without them you
    measure only whether the system finds things, never whether it
    invents them — and inventing is the failure that matters here.
    """
    notes: str = ""
    evidence: list[str] = Field(default_factory=list)
    """Exact quotes from the source that support the answer. Each must be
    printed on one of the expected pages (checked by evaluation.golden_check),
    so the relevance labels are verified, not guessed."""
    expected_numbers: list[str] = Field(default_factory=list)
    """Numbers an answer must state exactly ("2.5 mg", "0.69", "35 days")."""


# ------------------------------------------------------------
# Relevance
# ------------------------------------------------------------


def is_relevant(hit: dict, expected: ExpectedSource, strict: bool = False) -> bool:
    """Whether a retrieved hit satisfies the expected source.

    strict=True requires a chunk-ID match and is only meaningful when the
    chunking config has not changed since the golden set was written.
    """
    if strict and expected.chunk_ids:
        return str(hit.get("chunk_id")) in set(expected.chunk_ids)

    pages = expected.relevant_pages
    if not pages:
        return False

    if expected.document_id and hit.get("document_id") != expected.document_id:
        return False

    return int(hit.get("page_no", -1)) in pages


def relevance_vector(
    hits: list[dict], expected: ExpectedSource, strict: bool = False
) -> list[int]:
    """1/0 per retrieved position, in rank order.

    Each distinct relevant source is credited ONCE. With page-level
    matching several retrieved chunks routinely map to the same expected
    page; counting each of them as a separate hit inflates DCG above the
    ideal DCG (which is computed over the number of distinct relevant
    sources) and produces nDCG > 1.0. The second chunk from an
    already-credited page is redundant evidence, not new evidence.
    """
    seen: set = set()
    out: list[int] = []

    for hit in hits:
        if not is_relevant(hit, expected, strict):
            out.append(0)
            continue

        key = (
            str(hit.get("chunk_id"))
            if strict and expected.chunk_ids
            else int(hit.get("page_no", -1))
        )
        if key in seen:
            out.append(0)  # already credited
        else:
            seen.add(key)
            out.append(1)

    return out


# ------------------------------------------------------------
# Retrieval metrics
# ------------------------------------------------------------


def recall_at_k(relevance: list[int], total_relevant: int, k: int) -> float:
    """Share of relevant items appearing in the top k.

    The ceiling on everything downstream: evidence absent from the
    candidate set cannot be recovered by reranking or by the model.
    """
    if total_relevant <= 0:
        return 0.0
    return min(sum(relevance[:k]), total_relevant) / total_relevant


def precision_at_k(relevance: list[int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(relevance[:k]) / k


def hit_at_k(relevance: list[int], k: int) -> float:
    """1.0 if anything relevant appears in the top k."""
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: list[int]) -> float:
    for i, r in enumerate(relevance, start=1):
        if r:
            return 1.0 / i
    return 0.0


def dcg(relevance: list[int], k: int) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(relevance[:k]))


def ndcg_at_k(relevance: list[int], total_relevant: int, k: int) -> float:
    """Rank-weighted relevance.

    Distinguishes "correct chunk at position 1" from "correct chunk at
    position 6" — which recall cannot, and which decides whether the
    model actually reads the evidence.
    """
    ideal = dcg([1] * min(total_relevant, k), k)
    if ideal <= 0:
        return 0.0
    # Clamp as defence in depth: nDCG is a ratio to the ideal ranking and
    # is not meaningful above 1.0.
    return min(dcg(relevance, k) / ideal, 1.0)


# ------------------------------------------------------------
# Per-item result
# ------------------------------------------------------------


class ItemResult(BaseModel):
    """Metrics for one golden-set question."""

    item_id: str
    question: str
    content_type: str = "text"
    answer_type: str = "extractive"
    unanswerable: bool = False

    recall_at_5: float = 0.0
    recall_at_20: float = 0.0
    precision_at_5: float = 0.0
    ndcg_at_5: float = 0.0
    mrr: float = 0.0
    hit_at_1: float = 0.0

    abstained: bool = False
    answer: str = ""
    citation_coverage: float = 0.0
    has_invalid_citation: bool = False
    numeric_exactness: Optional[float] = None
    """Share of the item's expected_numbers the answer states exactly; None
    when the item has none or no answer was given."""
    missing_numbers: list[str] = Field(default_factory=list)

    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    error: Optional[str] = None

    @property
    def correct_abstention(self) -> bool:
        """Refused a question that genuinely has no answer."""
        return self.unanswerable and self.abstained

    @property
    def false_answer(self) -> bool:
        """Answered a question that has no supporting evidence.

        The metric that matters most for contract retrieval. A confident
        wrong answer about a liability cap is worse than a refusal
        because it is indistinguishable from a correct one.
        """
        return self.unanswerable and not self.abstained

    @property
    def missed_answer(self) -> bool:
        """Refused a question that was answerable — over-caution."""
        return not self.unanswerable and self.abstained


def score_item(
    item: GoldenItem, hits: list[dict], strict: bool = False
) -> ItemResult:
    """Compute retrieval metrics for one item."""
    result = ItemResult(
        item_id=item.id,
        question=item.question,
        content_type=item.content_type,
        answer_type=item.answer_type,
        unanswerable=item.unanswerable,
    )

    if item.unanswerable:
        return result  # retrieval metrics are undefined without a target

    relevance = relevance_vector(hits, item.expected_source, strict)
    total = max(len(item.expected_source.relevant_pages), 1)

    result.recall_at_5 = recall_at_k(relevance, total, 5)
    result.recall_at_20 = recall_at_k(relevance, total, 20)
    result.precision_at_5 = precision_at_k(relevance, 5)
    result.ndcg_at_5 = ndcg_at_k(relevance, total, 5)
    result.mrr = reciprocal_rank(relevance)
    result.hit_at_1 = hit_at_k(relevance, 1)
    return result


# ------------------------------------------------------------
# Numeric exactness
# ------------------------------------------------------------
#
# A drug-information answer is wrong if a dose, rate or hazard ratio is
# wrong, however well it reads. Each golden item lists the numbers its
# answer must state ("2.5 mg", "0.69", "5 to 9 hours"); an answer scores the
# share it states exactly. Values compare numerically ("0.90" == "0.9"), a
# unit must follow its number ("35 days" also matches "35-day"), and a
# number never matches inside another ("0.69" is not in "10.69").

CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?!\d|\.\d)")
RANGE_JOIN = re.compile(r"\s*(?:to|-|–|—|and)\s*", re.I)
EXPECTED = re.compile(r"^\s*(\D*?)\s*(\d+(?:\.\d+)?)(?:\s*(?:to|-|–)\s*(\d+(?:\.\d+)?))?\s*(.*?)\s*$")
UNIT_ALIASES = {"%": ("%", "percent")}


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").replace("−", "-")
    text = CITATION.sub(" ", text)                       # "[1]" is a marker, not a number
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)      # 27,395 -> 27395


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def _unit_follows(rest: str, unit: str) -> bool:
    """The text right after a number starts with the unit ("days" also accepts "-day")."""
    if not unit:
        return True
    rest = _squash(rest).lstrip("-")
    for variant in UNIT_ALIASES.get(unit, (unit,)):
        u = _squash(variant)
        if rest.startswith(u) or (u.endswith("s") and u[:-1].isalpha() and rest.startswith(u[:-1])):
            return True
    return False


def number_stated(expected: str, answer: str) -> bool:
    """Whether the answer states the expected number, with its unit."""
    match = EXPECTED.match(_clean(expected))
    if not match:
        return _squash(expected) in _squash(answer)
    prefix, low, high, unit = match.groups()
    text = _clean(answer)

    for found in NUMBER.finditer(text):
        if float(found.group()) != float(low):
            continue
        if prefix and not _squash(text[: found.start()]).endswith(_squash(prefix)):
            continue
        end = found.end()
        if high:
            join = RANGE_JOIN.match(text, end)
            second = NUMBER.match(text, join.end()) if join else None
            if not second or float(second.group()) != float(high):
                continue
            end = second.end()
        elif unit:
            # "2°C" is also stated by "2-8°C" and "2°C to 8°C".
            join = RANGE_JOIN.match(text, end)
            second = NUMBER.match(text, join.end()) if join else None
            if second and not _unit_follows(text[end:], unit):
                end = second.end()
        if _unit_follows(text[end:end + 30], unit):
            return True
    return False


def numeric_exactness(expected_numbers: list[str], answer: str) -> tuple[Optional[float], list[str]]:
    """(share of expected numbers stated, the ones missing); None without targets."""
    if not expected_numbers:
        return None, []
    missing = [n for n in expected_numbers if not number_stated(n, answer)]
    return 1 - len(missing) / len(expected_numbers), missing


# ------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


class EvalSummary(BaseModel):
    """Aggregate metrics for one configuration."""

    config_id: str
    golden_set_version: str = ""
    n_items: int = 0
    n_answerable: int = 0
    n_unanswerable: int = 0

    recall_at_5: float = 0.0
    recall_at_20: float = 0.0
    precision_at_5: float = 0.0
    ndcg_at_5: float = 0.0
    mrr: float = 0.0
    hit_at_1: float = 0.0

    correct_abstention_rate: float = 0.0
    false_answer_rate: float = 0.0
    missed_answer_rate: float = 0.0
    citation_coverage: float = 0.0
    invalid_citation_rate: float = 0.0
    numeric_exactness: float = 0.0
    n_numeric: int = 0

    p50_retrieval_ms: float = 0.0
    p95_retrieval_ms: float = 0.0
    p50_total_ms: float = 0.0
    p95_total_ms: float = 0.0

    by_content_type: dict[str, float] = Field(default_factory=dict)
    errors: int = 0

    def table(self) -> str:
        rows = [
            ("Recall@5", f"{self.recall_at_5:.3f}"),
            ("Recall@20", f"{self.recall_at_20:.3f}"),
            ("nDCG@5", f"{self.ndcg_at_5:.3f}"),
            ("MRR", f"{self.mrr:.3f}"),
            ("Hit@1", f"{self.hit_at_1:.3f}"),
            ("Correct abstention", f"{self.correct_abstention_rate:.3f}"),
            ("False-answer rate", f"{self.false_answer_rate:.3f}"),
            ("Missed-answer rate", f"{self.missed_answer_rate:.3f}"),
            ("Citation coverage", f"{self.citation_coverage:.3f}"),
            ("Numeric exactness", f"{self.numeric_exactness:.3f} (n={self.n_numeric})"
             if self.n_numeric else "-"),
            ("Retrieval p50/p95 ms", f"{self.p50_retrieval_ms:.0f}/{self.p95_retrieval_ms:.0f}"),
            ("Total p50/p95 ms", f"{self.p50_total_ms:.0f}/{self.p95_total_ms:.0f}"),
        ]
        width = max(len(k) for k, _ in rows)
        lines = [f"  {k.ljust(width)}  {v}" for k, v in rows]
        header = f"{self.config_id}  (n={self.n_items}, {self.n_unanswerable} unanswerable)"
        return header + "\n" + "\n".join(lines)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(len(ordered) * pct), len(ordered) - 1)
    return ordered[idx]


def summarize(
    results: list[ItemResult], config_id: str, golden_set_version: str = ""
) -> EvalSummary:
    """Aggregate per-item results.

    Retrieval metrics average over answerable items only; abstention
    metrics over the unanswerable ones. Mixing them produces a number
    that moves for two unrelated reasons and cannot be acted on.
    """
    answerable = [r for r in results if not r.unanswerable]
    unanswerable = [r for r in results if r.unanswerable]
    answered = [r for r in results if not r.abstained]

    summary = EvalSummary(
        config_id=config_id,
        golden_set_version=golden_set_version,
        n_items=len(results),
        n_answerable=len(answerable),
        n_unanswerable=len(unanswerable),
        recall_at_5=_mean(r.recall_at_5 for r in answerable),
        recall_at_20=_mean(r.recall_at_20 for r in answerable),
        precision_at_5=_mean(r.precision_at_5 for r in answerable),
        ndcg_at_5=_mean(r.ndcg_at_5 for r in answerable),
        mrr=_mean(r.mrr for r in answerable),
        hit_at_1=_mean(r.hit_at_1 for r in answerable),
        correct_abstention_rate=_mean(
            1.0 if r.correct_abstention else 0.0 for r in unanswerable
        ),
        false_answer_rate=_mean(
            1.0 if r.false_answer else 0.0 for r in unanswerable
        ),
        missed_answer_rate=_mean(
            1.0 if r.missed_answer else 0.0 for r in answerable
        ),
        citation_coverage=_mean(r.citation_coverage for r in answered),
        invalid_citation_rate=_mean(
            1.0 if r.has_invalid_citation else 0.0 for r in answered
        ),
        errors=sum(1 for r in results if r.error),
    )

    numeric = [r.numeric_exactness for r in results if r.numeric_exactness is not None]
    summary.n_numeric = len(numeric)
    summary.numeric_exactness = _mean(numeric)

    retrieval_times = [r.retrieval_ms for r in results if r.retrieval_ms]
    total_times = [r.retrieval_ms + r.generation_ms for r in results]
    summary.p50_retrieval_ms = _percentile(retrieval_times, 0.50)
    summary.p95_retrieval_ms = _percentile(retrieval_times, 0.95)
    summary.p50_total_ms = _percentile(total_times, 0.50)
    summary.p95_total_ms = _percentile(total_times, 0.95)

    # Per content type: aggregates hide that image retrieval is broken.
    for content_type in {r.content_type for r in answerable}:
        subset = [r for r in answerable if r.content_type == content_type]
        summary.by_content_type[content_type] = _mean(r.ndcg_at_5 for r in subset)

    return summary


def compare(summaries: list[EvalSummary]) -> str:
    """Side-by-side table. The first summary is the baseline."""
    if not summaries:
        return "(no results)"

    metrics = [
        ("Recall@5", "recall_at_5", 3),
        ("Recall@20", "recall_at_20", 3),
        ("nDCG@5", "ndcg_at_5", 3),
        ("MRR", "mrr", 3),
        ("Hit@1", "hit_at_1", 3),
        ("False-answer", "false_answer_rate", 3),
        ("Missed-answer", "missed_answer_rate", 3),
        ("p95 retrieval ms", "p95_retrieval_ms", 0),
    ]

    name_width = max(len(m[0]) for m in metrics) + 2
    col_width = max(max(len(s.config_id) for s in summaries), 12) + 2

    header = "Metric".ljust(name_width) + "".join(
        s.config_id.rjust(col_width) for s in summaries
    )
    if len(summaries) > 1:
        header += "  delta"

    lines = [header, "-" * len(header)]

    for label, attr, digits in metrics:
        row = label.ljust(name_width)
        values = [getattr(s, attr) for s in summaries]
        row += "".join(f"{v:.{digits}f}".rjust(col_width) for v in values)

        if len(values) > 1:
            base, last = values[0], values[-1]
            if base:
                pct = (last - base) / base * 100
                row += f"  {pct:+.1f}%"
        lines.append(row)

    return "\n".join(lines)