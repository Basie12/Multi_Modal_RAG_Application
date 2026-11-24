# -*- coding: utf-8 -*-
"""
src/parsing/figures.py

Which embedded images are figures, what their printed caption is, and a
rendering of them a model can read.

FDA labels number their figures ("Figure 18: Kaplan-Meier Curve for
Progression-Free Survival in KEYNOTE-A39"). Survival curves and
drug-interaction forest plots carry results the text does not repeat, so
they are worth sending to the model. Everything else on those pages, such as
chemical structures, carton artwork and Instructions-for-Use drawings, has
no "Figure N" caption, and is not.

A caption sits just above its figure, or, when the figure did not fit, at the
bottom of the previous page; a caption below a figure is only a last resort. A
figure that overflows onto the next page reuses the caption, marked
"(continued)".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pymupdf as fitz

CAPTION = re.compile(r"^\s*Figure\s+(\d+[A-Za-z]?)\s*[:.]")
MAX_CAPTION_CHARS = 300
BELOW_LIMIT_PT = 60          # a caption below the figure must be this close
MARGIN_PT = 6                # padding around the rendered region


@dataclass
class FigureCaption:
    label: str               # "Figure 18"
    text: str                # the full caption, wrapped lines joined
    page_number: int         # where the caption is printed
    continued: bool = False  # this image continues a figure from the previous page


def _caption_lines(page: fitz.Page) -> list[tuple[fitz.Rect, str]]:
    """(line rect, caption text) for every line starting "Figure N:".

    The caption text is the whole text block from that line on, so a caption
    that wraps onto a second line is kept whole.
    """
    out = []
    for block in page.get_text("dict")["blocks"]:
        lines = [
            (fitz.Rect(l["bbox"]), "".join(s["text"] for s in l["spans"]).strip())
            for l in block.get("lines", [])
        ]
        for i, (rect, text) in enumerate(lines):
            if CAPTION.match(text):
                rest = " ".join(t for _, t in lines[i:] if t)
                out.append((rect, " ".join(rest.split())[:MAX_CAPTION_CHARS]))
    return out


def find_caption(
    doc: fitz.Document, page_index: int, image_rect: fitz.Rect
) -> Optional[FigureCaption]:
    """The printed caption of the image at `image_rect`, or None if it has none."""
    page = doc[page_index]
    caps = _caption_lines(page)

    above = [(image_rect.y0 - r.y1, t) for r, t in caps if r.y1 <= image_rect.y0 + 5]
    if above:
        return _make(min(above)[1], page_index + 1)

    # Figure pushed to the next page: its caption ends the previous one. This
    # must be checked before "below": a caption under a top-of-page figure is
    # usually the NEXT figure's (labels print captions above figures). Trying
    # "below" first gave 10 of Keytruda's 52 figures their neighbour's caption.
    if page_index > 0 and image_rect.y0 < page.rect.height / 2:
        previous = _caption_lines(doc[page_index - 1])
        if previous:
            return _make(previous[-1][1], page_index, continued=_has_figure_below(
                doc[page_index - 1], previous[-1][0]))

    # Last resort, for documents that print captions under their figures.
    below = [(r.y0 - image_rect.y1, t) for r, t in caps if r.y0 >= image_rect.y1 - 5]
    if below and min(below)[0] <= BELOW_LIMIT_PT:
        return _make(min(below)[1], page_index + 1)
    return None


def _has_figure_below(page: fitz.Page, caption_rect: fitz.Rect) -> bool:
    """Whether the caption already labels an image on its own page."""
    return any(
        fitz.Rect(info["bbox"]).y0 >= caption_rect.y1 - 5
        for info in page.get_image_info()
    )


def _make(text: str, page_number: int, continued: bool = False) -> FigureCaption:
    label = f"Figure {CAPTION.match(text).group(1)}"
    return FigureCaption(label=label, text=text, page_number=page_number, continued=continued)


def render_figure(
    page: fitz.Page, image_rect: fitz.Rect, path: Path, scale: float, xref: int = 0
) -> Path:
    """Render the figure as a reader sees it.

    Normally the page region is rendered rather than the embedded bitmap
    saved: that keeps whatever the PDF draws on top of it (axis labels,
    legends, "Number at risk" rows drawn as text) and composites transparency
    onto the page. But a figure can be one bitmap placed across a page break
    (Xarelto Figure 3 runs off the bottom of p. 41 and on from the top of
    p. 42); each page shows only part of it, so then the whole bitmap is
    used instead.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if xref and not _fits_on_page(image_rect, page.rect):
        pix = fitz.Pixmap(page.parent, xref)
        if pix.n - pix.alpha >= 4:                    # CMYK and the like: PNG needs RGB
            pix = fitz.Pixmap(fitz.csRGB, pix)
        pix.save(str(path))
        return path
    clip = (image_rect + (-MARGIN_PT, -MARGIN_PT, MARGIN_PT, MARGIN_PT)) & page.rect
    page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip).save(str(path))
    return path


def _fits_on_page(image_rect: fitz.Rect, page_rect: fitz.Rect, tolerance: float = 2.0) -> bool:
    return (
        image_rect.y0 >= page_rect.y0 - tolerance
        and image_rect.y1 <= page_rect.y1 + tolerance
        and image_rect.x0 >= page_rect.x0 - tolerance
        and image_rect.x1 <= page_rect.x1 + tolerance
    )
