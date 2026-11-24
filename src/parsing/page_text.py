# -*- coding: utf-8 -*-
"""
src/parsing/page_text.py

PyMuPDF selectable-text extraction and page rendering.

Fast and CPU-light — this is the stage that decides whether the expensive
stages need to run at all.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

import pymupdf as fitz

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.core.models import BBox, PageRecord
from src.parsing.ocr import OcrRunner

logger = CustomLogger().get_logger(__name__)

_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Collapse whitespace for stable hashing across re-parses."""
    return _WHITESPACE.sub(" ", text).strip()


def page_scan_coverage(page: fitz.Page, xref: Optional[int] = None) -> float:
    """Largest share of the page area covered by one placed image (0..1).

    ~1.0 means the page is a scan. Pass `xref` to measure one image only.
    """
    page_area = page.rect.get_area()
    if page_area <= 0:
        return 0.0
    best = 0.0
    for info in page.get_image_info(xrefs=True):
        if xref is not None and info.get("xref") != xref:
            continue
        rect = fitz.Rect(info["bbox"]) & page.rect
        best = max(best, rect.get_area() / page_area)
    return min(best, 1.0)


class PageTextExtractor:
    """Extracts text per page, renders only when OCR will actually run."""

    def __init__(
        self,
        page_image_dir: Path,
        ocr: Optional[OcrRunner] = None,
        render_scale: Optional[float] = None,
        render_format: Optional[str] = None,
        scan_coverage: Optional[float] = None,
        quality_margin: Optional[float] = None,
    ):
        self.page_image_dir = Path(page_image_dir)
        self.ocr = ocr
        self.render_scale = render_scale or settings.render_scale
        self.render_format = render_format or settings.render_format
        self.scan_coverage = (
            scan_coverage if scan_coverage is not None else settings.ocr_scan_coverage
        )
        self.quality_margin = (
            quality_margin if quality_margin is not None else settings.ocr_quality_margin
        )

    def extract(self, pdf: fitz.Document, page_index: int) -> PageRecord:
        """Build a PageRecord for one page."""
        page = pdf[page_index]
        page_number = page_index + 1

        # sort=True: top-to-bottom, left-to-right. The content stream order is
        # whatever the PDF producer wrote; on FDA labels it puts a list's
        # bullets and headings before their text (Eliquis Highlights).
        selectable_text = page.get_text("text", sort=True).strip()
        char_count = len(selectable_text)
        images = page.get_images(full=True)

        record = PageRecord(
            page_number=page_number,
            text=selectable_text,
            char_count=char_count,
            image_count=len(images),
            width=page.rect.width,
            height=page.rect.height,
            page_sha256=hashlib.sha256(
                normalize_text(selectable_text).encode("utf-8")
            ).hexdigest(),
        )

        record.is_scanned = page_scan_coverage(page) >= self.scan_coverage

        # The gate. Render and OCR when there is no usable text, or when the
        # page is a scan whose text layer came from the scanner's own OCR.
        needs_ocr = self.ocr is not None and self.ocr.should_ocr(selectable_text)
        rescan = self.ocr is not None and not needs_ocr and record.is_scanned
        record.has_selectable_text = not needs_ocr

        if not (needs_ocr or rescan):
            record.ocr_skipped_reason = (
                f"short_text_layer_kept ({char_count} chars, has words)"
                if self.ocr is not None and 0 < char_count < self.ocr.min_chars
                else f"selectable_text_present ({char_count} chars)"
            )
            return record

        image_path = self._render(page, page_number)
        record.page_image_path = str(image_path)
        record.ocr_text = self.ocr.run(image_path)
        record.ocr_applied = True

        if OcrRunner.is_failure_marker(record.ocr_text):
            logger.warning("page_ocr_unusable", page_number=page_number)

        if needs_ocr:
            record.text_source = "ocr"
            return record

        # Scanned page with a text layer: keep the better of the two.
        use_ocr, layer_q, ocr_q = OcrRunner.prefer_ocr(
            selectable_text, record.ocr_text, self.quality_margin
        )
        record.text_layer_quality = round(layer_q, 3)
        record.ocr_quality = round(ocr_q, 3)
        record.text_source = "ocr" if use_ocr else "text_layer"
        if not use_ocr:
            record.ocr_skipped_reason = (
                f"scan_text_layer_kept (layer {layer_q:.2f} vs ocr {ocr_q:.2f})"
            )
        return record

    def _render(self, page: fitz.Page, page_number: int) -> Path:
        """Rasterize a page for OCR input."""
        self.page_image_dir.mkdir(parents=True, exist_ok=True)
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(self.render_scale, self.render_scale)
        )
        path = self.page_image_dir / f"page_{page_number:03d}.{self.render_format}"
        try:
            pixmap.save(str(path))
        except Exception:
            # Older PyMuPDF builds may lack WebP support; PNG always works.
            path = self.page_image_dir / f"page_{page_number:03d}.png"
            pixmap.save(str(path))
        return path

    @staticmethod
    def text_blocks(page: fitz.Page) -> list[tuple[str, BBox]]:
        """Text blocks with bounding boxes, for chunk-level source highlighting."""
        blocks: list[tuple[str, BBox]] = []
        for x0, y0, x1, y1, text, _block_no, block_type in page.get_text("blocks"):
            if block_type != 0:  # 0 = text, 1 = image
                continue
            cleaned = text.strip()
            if cleaned:
                blocks.append((cleaned, BBox(x0=x0, y0=y0, x1=x1, y1=y1)))
        return blocks
