"""Figures: caption matching, rendering, image chunks, and the figure slot.

In-memory PDFs shaped like the cases met in the FDA labels; no Tesseract,
model or network needed.
"""

import io

import pymupdf
import pytest
from PIL import Image

from src.core.models import ImageRecord, PageRecord
from src.parsing.chunker import Chunker
from src.parsing.figures import find_caption, render_figure
from src.parsing.images import ImageExtractor
from src.retrieval.service import RetrievedChunk, with_figure_slot

W, H = 612, 792


def _png(w=400, h=300, color=200) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (w, h), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _doc(*pages):
    """pages: lists of ("text", y, str) and ("image", y0, y1) items."""
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=W, height=H)
        for item in items:
            if item[0] == "text":
                page.insert_text((72, item[1]), item[2], fontsize=9)
            else:
                page.insert_image(pymupdf.Rect(72, item[1], 540, item[2]), stream=_png(color=item[3] if len(item) > 3 else 200))
    return doc


def _rect(doc, pno, k=0):
    return pymupdf.Rect(doc[pno].get_image_info()[k]["bbox"])


# ------------------------------------------------------------
# Caption matching
# ------------------------------------------------------------


def test_caption_above_the_figure():
    doc = _doc([("text", 100, "Figure 2: Kaplan-Meier Curve for Progression-Free Survival in KEYNOTE-002"),
                ("image", 110, 400)])
    cap = find_caption(doc, 0, _rect(doc, 0))
    assert cap.label == "Figure 2" and "KEYNOTE-002" in cap.text and not cap.continued


def test_caption_on_previous_page_for_a_figure_pushed_over():
    doc = _doc([("text", 400, "Body text."), ("text", 760, "Figure 18: Kaplan-Meier Curve in KEYNOTE-A39")],
               [("image", 40, 400)])
    cap = find_caption(doc, 1, _rect(doc, 1))
    assert cap.label == "Figure 18" and cap.page_number == 1 and not cap.continued


def test_previous_page_caption_wins_over_the_next_figures_caption_below():
    # The Keytruda bug: a top-of-page figure took the NEXT figure's caption.
    doc = _doc([("text", 760, "Figure 17: Curve for Event-Free Survival")],
               [("image", 40, 300), ("text", 330, "Figure 18: Curve for Overall Survival"), ("image", 340, 600, 120)])
    assert find_caption(doc, 1, _rect(doc, 1, 0)).label == "Figure 17"
    assert find_caption(doc, 1, _rect(doc, 1, 1)).label == "Figure 18"


def test_figure_continuing_from_previous_page_is_marked():
    doc = _doc([("text", 500, "Figure 3: Effect of Coadministered Drugs"), ("image", 510, 780)],
               [("image", 40, 300, 120)])
    cap = find_caption(doc, 1, _rect(doc, 1))
    assert cap.label == "Figure 3" and cap.continued


@pytest.mark.parametrize("items", [
    [("text", 100, "The structural formula is:"), ("image", 110, 300)],       # chemical structure
    [("image", 40, 700)],                                                     # carton art
])
def test_images_without_a_figure_caption_are_not_figures(items):
    doc = _doc(items)
    assert find_caption(doc, 0, _rect(doc, 0)) is None


# ------------------------------------------------------------
# Rendering
# ------------------------------------------------------------


def test_render_figure_region(tmp_path):
    doc = _doc([("image", 100, 400)])
    rect = _rect(doc, 0)                                # as placed (aspect ratio kept)
    out = render_figure(doc[0], rect, tmp_path / "f.png", scale=2.0)
    pix = pymupdf.Pixmap(str(out))
    assert abs(pix.width - (rect.width + 12) * 2) <= 2  # placed region plus margin, at 2x
    assert abs(pix.height - (rect.height + 12) * 2) <= 2


def test_figure_split_across_a_page_break_uses_the_whole_bitmap(tmp_path):
    # Xarelto Figure 3: one 900x1475 bitmap placed past the bottom of p.41.
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    page.insert_image(pymupdf.Rect(72, 300, 540, 1100), stream=_png(900, 1475))
    xref = page.get_images()[0][0]
    out = render_figure(page, pymupdf.Rect(page.get_image_info()[0]["bbox"]), tmp_path / "f.png", 2.0, xref=xref)
    pix = pymupdf.Pixmap(str(out))
    assert (pix.width, pix.height) == (900, 1475)


def test_extractor_records_figures_and_skips_small_images(tmp_path):
    doc = _doc([("text", 100, "Figure 1: Major Bleeding Hazard Ratios"), ("image", 110, 500)],
               [("text", 100, "Figure 9: tiny icon")])
    doc[1].insert_image(pymupdf.Rect(72, 110, 110, 150), stream=_png(150, 150, 90))   # < 8% of the page
    ex = ImageExtractor(image_dir=tmp_path, ocr=None)
    for i in range(len(doc)):
        ex.extract_from_page(doc, i)
    figs = [r for r in ex.records if r.is_figure]
    assert [r.figure_label for r in figs] == ["Figure 1"]
    assert figs[0].caption.startswith("Figure 1: Major Bleeding") and figs[0].bbox is not None


# ------------------------------------------------------------
# Image chunks
# ------------------------------------------------------------


def _record(**kw):
    base = dict(image_sha256="abc123", image_path="/x.png", image_ext="png", pages=[3],
                caption="Figure 21: Kaplan-Meier Curve for Overall Survival in KEYNOTE-B15",
                figure_label="Figure 21", figure_path="/fig21.png")
    base.update(kw)
    return ImageRecord(**base)


def _chunker_with_pages():
    pages = [PageRecord(page_number=n, text=t, char_count=len(t), has_selectable_text=True) for n, t in [
        (1, "ARTICLE 14. STUDIES\nSee below."),
        (2, "Figure 21: Kaplan-Meier Curve for Overall Survival in KEYNOTE-B15"),
        (3, "ARTICLE 15. STORAGE\nKeep cold.")]]
    chunker = Chunker(doc_title="doc")
    chunker.chunk_pages(pages)
    return chunker


def test_figure_chunk_carries_caption_ocr_image_and_caption_section():
    chunker = _chunker_with_pages()
    rec = _record(ocr_text="Number at Risk\nPerioperative KEYTRUDA+EV 405 396")
    [chunk] = chunker.chunk_figures([rec])
    assert chunk.content_type.value == "image"
    assert chunk.metadata["image_uri"] == "/fig21.png" and chunk.metadata["figure"] == "Figure 21"
    assert "FIGURE: Figure 21: Kaplan-Meier" in chunk.text and "Number at Risk Perioperative" in chunk.text
    # Section of the text where the caption is printed (p.2, still § 14), not § 15 on p.3.
    assert chunk.section_ref == "14"


def test_non_figures_and_failed_ocr_are_handled():
    chunker = _chunker_with_pages()
    plain = _record(caption=None, figure_label=None, figure_path=None)
    failed = _record(ocr_text="[OCR_FAILED: boom]")
    chunks = chunker.chunk_figures([plain, failed])
    assert len(chunks) == 1 and "OCR" not in chunks[0].text.split("FIGURE:")[1].split("\n", 1)[-1][:20]


def test_continued_figure_says_so():
    [chunk] = _chunker_with_pages().chunk_figures([_record(figure_continued=True)])
    assert "FIGURE (continued): Figure 21" in chunk.text


# ------------------------------------------------------------
# Figure slot
# ------------------------------------------------------------


def _ranked(kinds):
    return [RetrievedChunk(chunk_id=str(i), document_id="d", page_no=i + 1, content_type=k, text=k, score=1 - i / 100)
            for i, k in enumerate(kinds)]


def test_figure_just_below_the_cut_replaces_the_last_chunk():
    ranked = _ranked(["text"] * 9 + ["image"])          # figure ranked 10th (Keytruda Figure 21)
    selected = with_figure_slot(ranked, top_k=6, window=10)
    assert len(selected) == 6 and selected[-1].content_type == "image" and selected[:5] == ranked[:5]


@pytest.mark.parametrize("kinds, window", [
    (["text"] * 10 + ["image"], 10),                    # figure outside the window
    (["text", "image"] + ["text"] * 8, 10),             # a figure already selected
    (["text"] * 9 + ["image"], 0),                      # disabled
])
def test_figure_slot_leaves_selection_alone(kinds, window):
    ranked = _ranked(kinds)
    assert with_figure_slot(ranked, top_k=6, window=window) == ranked[:6]
