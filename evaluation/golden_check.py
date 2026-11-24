# -*- coding: utf-8 -*-
"""
evaluation/golden_check.py

Verifies a golden set against the PDFs it was written from.

Every answerable item lists exact evidence quotes and the pages that hold
the answer. Retrieval is scored by page, so a wrong page silently turns a
correct retrieval into a miss. This check fails when a quote is not
printed on any of the item's expected pages, when an item has no pages,
or when a document is missing.

    python -m evaluation.golden_check evaluation/golden_set_labels.jsonl data/fda/pdf

Text is compared with whitespace collapsed, case ignored and quotes and
dashes folded, because PDF text wraps lines and uses typographic marks.
"""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

import pymupdf as fitz

from evaluation.metrics import GoldenItem

FOLD = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", " ": " "})


def normalize(text: str) -> str:
    return " ".join(text.translate(FOLD).lower().split())


@lru_cache(maxsize=16)
def page_texts(pdf_path: str) -> tuple[str, ...]:
    """Normalised text of every page, in reading order (as the parser reads it)."""
    with fitz.open(pdf_path) as doc:
        return tuple(normalize(page.get_text("text", sort=True)) for page in doc)


def locate(quote: str, pdf_path: Path) -> list[int]:
    """Pages (1-based) on which the quote is printed."""
    needle = normalize(quote)
    return [i + 1 for i, text in enumerate(page_texts(str(pdf_path))) if needle in text]


def check_item(item: GoldenItem, pdf_dir: Path) -> list[str]:
    """Problems with one item; empty when it is consistent with its PDF."""
    if item.unanswerable:
        return [] if not item.expected_source.relevant_pages else [
            f"{item.id}: unanswerable but lists pages"
        ]
    source = item.expected_source
    if not source.document_id:
        return [f"{item.id}: no document_id"]
    pdf = pdf_dir / f"{source.document_id}.pdf"
    if not pdf.exists():
        return [f"{item.id}: {pdf} not found"]
    if not source.relevant_pages:
        return [f"{item.id}: no expected pages"]
    if not item.evidence:
        return [f"{item.id}: no evidence quote"]

    problems = []
    for quote in item.evidence:
        found = locate(quote, pdf)
        if not found:
            problems.append(f"{item.id}: quote not in {pdf.name}: {quote!r}")
        elif not set(found) & source.relevant_pages:
            problems.append(
                f"{item.id}: quote is on p{found} but expected pages are "
                f"{sorted(source.relevant_pages)}: {quote!r}"
            )
    return problems


def check(items: list[GoldenItem], pdf_dir: Path) -> list[str]:
    problems = []
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            problems.append(f"{item.id}: duplicate id")
        seen.add(item.id)
        problems += check_item(item, pdf_dir)
    return problems


def main(argv: list[str]) -> int:
    from evaluation.runner import load_golden_set

    golden, pdf_dir = Path(argv[0]), Path(argv[1])
    items = load_golden_set(golden)
    problems = check(items, pdf_dir)
    for problem in problems:
        print(problem)
    answerable = sum(not i.unanswerable for i in items)
    print(f"{len(items)} items ({answerable} answerable) · {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
