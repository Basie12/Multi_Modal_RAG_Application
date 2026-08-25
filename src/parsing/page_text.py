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


class PageTextExtractor:
    """Extracts text per page, renders only when OCR will actually run."""

    def __init__(
        self,
        page_image_dir: Path,
        ocr: Optional[OcrRunner] = None,
        render_scale: Optional[float] = None,
        render_format: Optional[str] = None,
    ):
        self.page_image_dir = Path(page_image_dir)
        self.ocr = ocr
        self.render_scale = render_scale or settings.render_scale
        self.render_format = render_format or settings.render_format

    def extract(self, pdf: fitz.Document, page_index: int) -> PageRecord:
        """Build a PageRecord for one page."""
        page = pdf[page_index]
        page_number = page_index + 1

        selectable_text = page.get_text("text").strip()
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

        # The gate. Render and OCR only when there isn't usable text.
        needs_ocr = self.ocr is not None and self.ocr.should_ocr(selectable_text)
        record.has_selectable_text = not needs_ocr

        if not needs_ocr:
            record.ocr_skipped_reason = (
                f"selectable_text_present ({char_count} chars)"
            )
            return record

        image_path = self._render(page, page_number)
        record.page_image_path = str(image_path)
        record.ocr_text = self.ocr.run(image_path)
        record.ocr_applied = True

        if OcrRunner.is_failure_marker(record.ocr_text):
            logger.warning("page_ocr_unusable", page_number=page_number)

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
