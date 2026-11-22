# -*- coding: utf-8 -*-
"""
src/parsing/images.py

Embedded image extraction, deduplicated by content hash.

V1 extracted, wrote, and OCR'd every image on every page — so a letterhead
logo on a 400-page contract was processed 400 times. Deduplication happens
on the image bytes rather than the xref, because the same logo often has a
different xref on each page.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import pymupdf as fitz

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.core.models import ImageRecord
from src.parsing.ocr import OcrRunner
from src.parsing.page_text import page_scan_coverage

logger = CustomLogger().get_logger(__name__)


class ImageExtractor:
    """Extracts embedded images once per unique image, not once per page."""

    def __init__(
        self,
        image_dir: Path,
        ocr: Optional[OcrRunner] = None,
        min_pixels: Optional[int] = None,
        max_aspect_ratio: Optional[float] = None,
        scan_coverage: Optional[float] = None,
    ):
        self.image_dir = Path(image_dir)
        self.scan_coverage = (
            scan_coverage if scan_coverage is not None else settings.ocr_scan_coverage
        )
        self.ocr = ocr
        self.min_pixels = (
            min_pixels if min_pixels is not None else settings.min_image_pixels
        )
        self.max_aspect_ratio = (
            max_aspect_ratio
            if max_aspect_ratio is not None
            else settings.max_image_aspect_ratio
        )

        self._by_hash: dict[str, ImageRecord] = {}
        self.filtered_count = 0
        self.duplicate_count = 0

    # ------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------

    def _is_noise(self, width: int, height: int) -> bool:
        """Rules, borders, and decorative bars carry no retrievable content."""
        if width < self.min_pixels or height < self.min_pixels:
            return True
        if min(width, height) == 0:
            return True
        ratio = max(width, height) / min(width, height)
        return ratio > self.max_aspect_ratio

    # ------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------

    def extract_from_page(
        self, pdf: fitz.Document, page_index: int
    ) -> list[ImageRecord]:
        """Extract images on one page. Returns only images new to this document."""
        page_number = page_index + 1
        page = pdf[page_index]
        new_records: list[ImageRecord] = []

        for image_info in page.get_images(full=True):
            xref = image_info[0]

            try:
                base_image = pdf.extract_image(xref)
            except Exception as exc:
                logger.warning(
                    "image_extract_failed",
                    page_number=page_number,
                    xref=xref,
                    error=str(exc),
                )
                continue

            image_bytes = base_image["image"]
            width = base_image.get("width", 0)
            height = base_image.get("height", 0)

            if self._is_noise(width, height):
                self.filtered_count += 1
                continue

            digest = hashlib.sha256(image_bytes).hexdigest()

            # Seen already: record the extra page reference and move on.
            # No second write, no second OCR call.
            existing = self._by_hash.get(digest)
            if existing is not None:
                self.duplicate_count += 1
                existing.occurrences += 1
                if page_number not in existing.pages:
                    existing.pages.append(page_number)
                continue

            image_ext = base_image.get("ext", "png")
            self.image_dir.mkdir(parents=True, exist_ok=True)
            image_path = self.image_dir / f"img_{digest[:16]}.{image_ext}"
            image_path.write_bytes(image_bytes)

            # A full-page scan is the page itself: PageTextExtractor already
            # OCRs the rendered page, so OCRing it again here is pure cost.
            is_page_scan = page_scan_coverage(page, xref) >= self.scan_coverage

            record = ImageRecord(
                image_sha256=digest,
                image_path=str(image_path),
                image_ext=image_ext,
                width=width,
                height=height,
                pages=[page_number],
                is_page_scan=is_page_scan,
                ocr_text=(
                    self.ocr.run_on_bytes(image_bytes, hint=str(image_path))
                    if self.ocr and not is_page_scan
                    else ""
                ),
            )

            self._by_hash[digest] = record
            new_records.append(record)

        return new_records

    # ------------------------------------------------------------
    # Results
    # ------------------------------------------------------------

    @property
    def records(self) -> list[ImageRecord]:
        return list(self._by_hash.values())

    @property
    def repeated_images(self) -> list[ImageRecord]:
        """Images on multiple pages — letterhead, logos, watermarks.

        Strong candidates to exclude from retrieval entirely.
        """
        return [r for r in self._by_hash.values() if r.is_repeated]

    def reset(self) -> None:
        self._by_hash.clear()
        self.filtered_count = 0
        self.duplicate_count = 0
