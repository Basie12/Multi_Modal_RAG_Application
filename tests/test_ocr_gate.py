"""Scan detection, OCR quality scoring and the text-layer vs OCR choice.

Uses tiny in-memory PDFs, so no Tesseract binary or corpus file is needed.
"""

import io

import pymupdf
import pytest
from PIL import Image

from src.core.models import PageRecord
from src.parsing.ocr import OcrRunner, text_quality
from src.parsing.page_text import page_scan_coverage


def _png(width: int = 200, height: int = 260) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (width, height), color=255).save(buf, format="PNG")
    return buf.getvalue()


def _page_with_image(rect_fraction: float) -> pymupdf.Page:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    w, h = page.rect.width * rect_fraction, page.rect.height * rect_fraction
    page.insert_image(pymupdf.Rect(0, 0, w, h), stream=_png())
    page.insert_text((72, 72), "Some selectable text on the page.")
    return page


# ------------------------------------------------------------
# Scan detection
# ------------------------------------------------------------


def test_full_page_image_is_a_scan():
    assert page_scan_coverage(_page_with_image(1.0)) > 0.95


def test_small_figure_is_not_a_scan():
    assert page_scan_coverage(_page_with_image(0.3)) < 0.2


def test_text_only_page_has_no_coverage():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Digital text only.")
    assert page_scan_coverage(page) == 0.0


# ------------------------------------------------------------
# Quality score
# ------------------------------------------------------------


def test_clean_text_scores_high():
    text = "The Agreement becomes effective on June 13, 2023 for 5 years at $686,000."
    assert text_quality(text) == 1.0


@pytest.mark.parametrize(
    "garbled",
    ["CO_CIAL", "AGREEM_ENT", "miIestone", "4tuand", "E1", "$I0,000,000", "¢"],
)
def test_ocr_confusions_are_penalised(garbled):
    assert text_quality(garbled) == 0.0


def test_empty_text_scores_zero():
    assert text_quality("   ") == 0.0


# ------------------------------------------------------------
# Text layer vs OCR
# ------------------------------------------------------------

LAYER = "SPACE ACT AGREEM_ENT FOR CO_CIAL ORBITAL TRANSPORTATION located at 4tuand E Streets"
OCR = "SPACE ACT AGREEMENT FOR COMMERCIAL ORBITAL TRANSPORTATION located at 4th and E Streets"


def test_better_ocr_wins():
    use_ocr, layer_q, ocr_q = OcrRunner.prefer_ocr(LAYER, OCR, margin=0.05)
    assert use_ocr and ocr_q > layer_q


def test_clearly_worse_ocr_keeps_layer():
    use_ocr, _, _ = OcrRunner.prefer_ocr(OCR, LAYER, margin=0.05)
    assert not use_ocr


def test_truncated_ocr_keeps_layer():
    use_ocr, _, _ = OcrRunner.prefer_ocr(OCR, "SPACE ACT", margin=0.05)
    assert not use_ocr


def test_failed_ocr_keeps_layer():
    use_ocr, _, ocr_q = OcrRunner.prefer_ocr(LAYER, "[OCR_FAILED: boom]", margin=0.05)
    assert not use_ocr and ocr_q == 0.0


# ------------------------------------------------------------
# effective_text follows text_source
# ------------------------------------------------------------


def test_effective_text_follows_source():
    page = PageRecord(page_number=1, text="layer", ocr_text="ocr", has_selectable_text=True)
    assert page.effective_text == "layer"
    page.text_source = "ocr"
    assert page.effective_text == "ocr"
