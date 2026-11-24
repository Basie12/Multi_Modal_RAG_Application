# -*- coding: utf-8 -*-
"""
src/core/models.py

Typed domain models for the parsing pipeline.

V1 passed Dict[str, Any] between stages, so a missing or misspelled key
surfaced at index time rather than at parse time. These models make the
contract between stages explicit and validated.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ContentType(str, Enum):
    """What a chunk represents. Drives retrieval filtering and reporting."""

    TEXT = "text"
    PAGE_OCR = "page_ocr"
    TABLE_SUMMARY = "table_summary"
    TABLE_ROWS = "table_rows"
    IMAGE = "image"


class BBox(BaseModel):
    """Bounding box in PDF points, origin top-left.

    Carried through to citations so the UI can highlight the exact source
    region on the page render.
    """

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


class PageRecord(BaseModel):
    """One page of a PDF after text extraction and optional OCR."""

    page_number: int = Field(gt=0)
    text: str = ""
    ocr_text: str = ""
    ocr_applied: bool = False
    ocr_skipped_reason: Optional[str] = None
    has_selectable_text: bool = False
    char_count: int = 0
    image_count: int = 0
    width: float = 0.0
    height: float = 0.0
    page_image_path: Optional[str] = None
    page_sha256: str = ""
    is_scanned: bool = False
    """The page is (mostly) one image — a scan, possibly with a text layer."""
    text_source: Literal["text_layer", "ocr"] = "text_layer"
    """Which text `effective_text` returns."""
    text_layer_quality: Optional[float] = None
    ocr_quality: Optional[float] = None

    @property
    def effective_text(self) -> str:
        """One source only: the text layer or OCR, never both.

        V1 concatenated both, producing near-duplicate content in a single
        embedding and diluting the vector.
        """
        return self.ocr_text if self.text_source == "ocr" else self.text


class ImageRecord(BaseModel):
    """An embedded image, deduplicated across the whole document."""

    image_sha256: str
    image_path: str
    image_ext: str
    width: int = 0
    height: int = 0
    ocr_text: str = ""
    caption: Optional[str] = None
    """The printed caption ("Figure 18: Kaplan-Meier Curve for ..."), when the
    document numbers this image as a figure. Only captioned images become
    image chunks; see parsing.figures."""
    figure_label: Optional[str] = None     # "Figure 18"
    figure_path: Optional[str] = None
    """The figure region rendered from the page (what a reader sees), sent to
    the model as the image itself."""
    figure_continued: bool = False         # the rest of a figure begun on the previous page
    bbox: Optional[BBox] = None            # placement on its first page, PDF points
    pages: list[int] = Field(default_factory=list)
    occurrences: int = 1
    is_page_scan: bool = False
    """Covers (most of) its page: a scanned page, not a figure. Not OCR'd
    here — the page text stage OCRs the rendered page instead — and not a
    candidate for figure captioning."""

    @property
    def is_repeated(self) -> bool:
        """Appears on multiple pages — usually letterhead or a logo."""
        return self.occurrences > 1

    @property
    def is_figure(self) -> bool:
        return self.figure_path is not None


class TableRecord(BaseModel):
    """A table with every representation the retrieval design needs."""

    page_number: int = Field(gt=0)
    table_index: int = Field(gt=0)
    raw_table: list[list[Optional[str]]]
    markdown: str = ""
    csv: str = ""
    headers: list[str] = Field(default_factory=list)
    row_count: int = 0
    col_count: int = 0
    header_promoted: bool = False
    header_rows: int = 0            # rows of raw_table used as the header (0, 1 or 2)
    header_warning: Optional[str] = None
    caption: Optional[str] = None   # printed caption, e.g. "Table 3: Adverse Reactions ..."
    table_label: Optional[str] = None  # "Table 3"
    pages: list[int] = Field(default_factory=list)      # every page the table is printed on
    row_pages: list[int] = Field(default_factory=list)  # page of each body row
    summary: Optional[str] = None  # populated by enrichment in Phase 6

    @property
    def body(self) -> list[list[Optional[str]]]:
        """The data rows: raw_table without its header rows."""
        return self.raw_table[self.header_rows:]

    def page_of_row(self, index: int) -> int:
        """Page a body row is printed on (the table's first page if unknown)."""
        if 0 <= index < len(self.row_pages):
            return self.row_pages[index]
        return self.page_number

    @property
    def is_large(self) -> bool:
        """Large enough to warrant row-group chunking rather than one blob."""
        return self.row_count > 20


class Chunk(BaseModel):
    """A retrievable unit. One embedding per chunk."""

    chunk_no: int = Field(ge=0)
    page_number: int = Field(gt=0)
    content_type: ContentType
    text: str
    token_estimate: int = 0
    chunk_sha256: str = ""
    section_ref: Optional[str] = None
    bbox: Optional[BBox] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParseResult(BaseModel):
    """Everything one document produced."""

    source_path: str
    content_sha256: str
    page_count: int = 0
    pages: list[PageRecord] = Field(default_factory=list)
    images: list[ImageRecord] = Field(default_factory=list)
    tables: list[TableRecord] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    output_dir: Optional[str] = None

    # Cost and quality telemetry — the numbers Phase 1.5 is judged on
    ocr_pages: int = 0
    ocr_skipped_pages: int = 0
    images_deduplicated: int = 0
    images_filtered: int = 0
    parse_seconds: float = 0.0

    @property
    def ocr_rate(self) -> float:
        """Fraction of pages that needed OCR. V1's rate is always 1.0."""
        return self.ocr_pages / self.page_count if self.page_count else 0.0

    def summary(self) -> str:
        return (
            f"pages={self.page_count} "
            f"ocr={self.ocr_pages}/{self.page_count} ({self.ocr_rate:.0%}) "
            f"images={len(self.images)} (deduped {self.images_deduplicated}, "
            f"filtered {self.images_filtered}) "
            f"figures={sum(i.is_figure for i in self.images)} "
            f"tables={len(self.tables)} chunks={len(self.chunks)} "
            f"in {self.parse_seconds:.1f}s"
        )