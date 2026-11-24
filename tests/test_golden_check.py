"""The label golden set is verified against the PDFs it was written from."""

from pathlib import Path

import pymupdf as fitz
import pytest

from evaluation.golden_check import check, check_item, locate, normalize
from evaluation.metrics import ExpectedSource, GoldenItem
from evaluation.runner import load_golden_set

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "evaluation" / "golden_set_labels.jsonl"
PDF_DIR = ROOT / "data" / "fda" / "pdf"


@pytest.fixture
def pdf_dir(tmp_path):
    doc = fitz.open()
    for text in ("The recommended dose is 5 mg taken\norally twice daily.",
                 'Tablets are debossed with "894" on one side.'):
        doc.new_page().insert_text((72, 72), text)
    doc.save(tmp_path / "drugx.pdf")
    return tmp_path


def _item(pages, evidence, **kw):
    return GoldenItem(id="q1", question="?", evidence=evidence,
                      expected_source=ExpectedSource(document_id="drugx", pages=pages), **kw)


def test_quotes_match_across_line_breaks_case_and_typographic_quotes(pdf_dir):
    assert locate("5 MG TAKEN ORALLY twice daily", pdf_dir / "drugx.pdf") == [1]
    assert locate("debossed with “894”", pdf_dir / "drugx.pdf") == [2]      # label PDFs print curly quotes
    assert normalize("A – b  c") == "a - b c"


def test_consistent_item_passes(pdf_dir):
    assert check_item(_item([1], ["5 mg taken orally"]), pdf_dir) == []


def test_quote_on_another_page_is_reported(pdf_dir):
    [problem] = check_item(_item([1], ["“894” on one side"]), pdf_dir)
    assert "on p[2]" in problem


@pytest.mark.parametrize("item, message", [
    (_item([1], ["not in the label"]), "quote not in"),
    (_item([], ["5 mg"]), "no expected pages"),
    (_item([1], []), "no evidence"),
    (GoldenItem(id="q1", question="?", expected_source=ExpectedSource(document_id="other", pages=[1]),
                evidence=["x"]), "not found"),
    (GoldenItem(id="q1", question="?", unanswerable=True,
                expected_source=ExpectedSource(document_id="drugx", pages=[1])), "unanswerable but lists pages"),
])
def test_inconsistent_items_are_reported(pdf_dir, item, message):
    [problem] = check_item(item, pdf_dir)
    assert message in problem


def test_duplicate_ids_are_reported(pdf_dir):
    item = _item([1], ["5 mg"])
    assert any("duplicate id" in p for p in check([item, item], pdf_dir))


def test_label_golden_set_matches_the_label_pdfs():
    items = load_golden_set(LABELS)
    assert check(items, PDF_DIR) == []
    answerable = [i for i in items if not i.unanswerable]
    assert len(answerable) >= 40 and len(items) - len(answerable) >= 6
    assert {i.expected_source.document_id for i in answerable} == {"keytruda", "eliquis", "xarelto"}
    assert {i.content_type for i in answerable} >= {"text", "table", "image"}


def test_contract_golden_set_still_loads():
    items = load_golden_set()
    assert len(items) == 60 and all(i.evidence == [] for i in items)
