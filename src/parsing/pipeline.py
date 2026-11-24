# -*- coding: utf-8 -*-
"""
src/parsing/pipeline.py

Orchestrates the parsing stages into one ParseResult.

Each stage lives in its own module because each scales on a different
signal: text extraction is cheap, OCR is CPU-bound, image enrichment is
rate-limited. This class is what the Phase 3 worker fan-out will replace,
by dispatching per-page tasks instead of looping.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz

from config.settings import settings
from exception.custom_exception import DocumentPortalException
from logger.custom_logger import CustomLogger
from src.core.models import ParseResult
from src.parsing.chunker import Chunker
from src.parsing.images import ImageExtractor
from src.parsing.ocr import OcrRunner
from src.parsing.page_text import PageTextExtractor
from src.parsing.tables import TableExtractor

logger = CustomLogger().get_logger(__name__)


class ComplexPDFParser:
    """Parses a PDF into pages, images, tables, and chunks."""

    def __init__(
        self,
        pdf_path: str | Path,
        output_dir: Optional[str | Path] = None,
        tesseract_path: Optional[str] = None,
        render_scale: Optional[float] = None,
        ocr_min_chars: Optional[int] = None,
        doc_title: str = "",
    ):
        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir or settings.output_dir)
        self.image_dir = self.output_dir / "extracted_images"
        self.page_image_dir = self.output_dir / "page_images"
        self.doc_title = doc_title or self.pdf_path.stem.replace("_", " ")

        try:
            self._validate()
            self._make_dirs()

            self.ocr = OcrRunner(
                tesseract_cmd=tesseract_path,
                min_chars=ocr_min_chars,
            )
            self.page_extractor = PageTextExtractor(
                page_image_dir=self.page_image_dir,
                ocr=self.ocr,
                render_scale=render_scale,
            )
            self.image_extractor = ImageExtractor(
                image_dir=self.image_dir, ocr=self.ocr
            )
            self.table_extractor = TableExtractor(self.pdf_path)
            self.chunker = Chunker(doc_title=self.doc_title)

            logger.info(
                "pdf_parser_initialized",
                pdf_path=str(self.pdf_path),
                output_dir=str(self.output_dir),
                ocr_min_chars=self.ocr.min_chars,
            )
        except Exception as exc:
            logger.exception(
                "pdf_parser_initialization_failed",
                pdf_path=str(self.pdf_path),
                error=str(exc),
            )
            raise DocumentPortalException(
                "Failed to initialize the PDF parser", exc
            ) from exc

    # ------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------

    def _validate(self) -> None:
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

    def _make_dirs(self) -> None:
        """Create output directories, tolerating a read-only location.

        These hold debug artifacts. In a container the path may not be
        writable, and production ingestion passes save_output=False
        anyway — so an unwritable output dir must not fail the parse.
        """
        for directory in (self.output_dir, self.image_dir, self.page_image_dir):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except (PermissionError, OSError) as exc:
                logger.warning(
                    "output_dir_unwritable",
                    directory=str(directory),
                    error=str(exc),
                    note="parse artifacts will not be saved",
                )

    def _content_hash(self) -> str:
        """Document-level hash. An identical re-upload short-circuits ingest."""
        digest = hashlib.sha256()
        with open(self.pdf_path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    # ------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------

    def parse(self, save_output: bool = True) -> ParseResult:
        started = time.perf_counter()
        logger.info("pdf_parsing_started", pdf_path=str(self.pdf_path))

        try:
            result = ParseResult(
                source_path=str(self.pdf_path),
                content_sha256=self._content_hash(),
                output_dir=str(self.output_dir),
            )

            pdf = fitz.open(str(self.pdf_path))
            try:
                result.page_count = len(pdf)

                for page_index in range(len(pdf)):
                    page_record = self.page_extractor.extract(pdf, page_index)
                    result.pages.append(page_record)

                    if page_record.ocr_applied:
                        result.ocr_pages += 1
                    else:
                        result.ocr_skipped_pages += 1

                    self.image_extractor.extract_from_page(pdf, page_index)
            finally:
                pdf.close()

            result.images = self.image_extractor.records
            result.images_deduplicated = self.image_extractor.duplicate_count
            result.images_filtered = self.image_extractor.filtered_count

            logger.info(
                "pdf_content_extracted",
                pages=result.page_count,
                ocr_pages=result.ocr_pages,
                ocr_skipped=result.ocr_skipped_pages,
                images=len(result.images),
                deduped=result.images_deduplicated,
            )

            result.tables = self.table_extractor.extract()
            logger.info("pdf_tables_extracted", tables=len(result.tables))

            result.chunks = self.chunker.chunk_pages(result.pages)
            result.chunks += self.chunker.chunk_figures(result.images)
            result.chunks += self.chunker.chunk_tables(result.tables)
            logger.info("chunks_created", chunks=len(result.chunks))

            result.parse_seconds = time.perf_counter() - started

            if save_output:
                self.save_outputs(result)

            logger.info("pdf_parsing_completed", summary=result.summary())
            return result

        except DocumentPortalException:
            raise
        except Exception as exc:
            logger.exception(
                "pdf_parsing_failed",
                pdf_path=str(self.pdf_path),
                error=str(exc),
            )
            raise DocumentPortalException(
                f"Failed to parse PDF: {self.pdf_path}", exc
            ) from exc

    # ------------------------------------------------------------
    # Output
    # ------------------------------------------------------------

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, default=str)

    def save_outputs(self, result: ParseResult) -> None:
        dump = lambda items: [i.model_dump() for i in items]  # noqa: E731

        self._save_json(self.output_dir / "page_records.json", dump(result.pages))
        self._save_json(self.output_dir / "image_records.json", dump(result.images))
        self._save_json(self.output_dir / "table_records.json", dump(result.tables))
        self._save_json(self.output_dir / "chunks.json", dump(result.chunks))

        self._save_json(
            self.output_dir / "parse_stats.json",
            {
                "source_path": result.source_path,
                "content_sha256": result.content_sha256,
                "page_count": result.page_count,
                "ocr_pages": result.ocr_pages,
                "ocr_skipped_pages": result.ocr_skipped_pages,
                "ocr_rate": round(result.ocr_rate, 4),
                "images": len(result.images),
                "images_deduplicated": result.images_deduplicated,
                "images_filtered": result.images_filtered,
                "tables": len(result.tables),
                "chunks": len(result.chunks),
                "parse_seconds": round(result.parse_seconds, 3),
                "ocr_min_chars": self.ocr.min_chars,
            },
        )

        with open(
            self.output_dir / "chunks.md", "w", encoding="utf-8"
        ) as handle:
            for chunk in result.chunks:
                handle.write(f"\n\n## Chunk {chunk.chunk_no}\n")
                handle.write(
                    f"`{chunk.content_type.value}` · page {chunk.page_number}"
                )
                if chunk.section_ref:
                    handle.write(f" · § {chunk.section_ref}")
                handle.write(f" · ~{chunk.token_estimate} tokens\n\n")
                handle.write(chunk.text)
                handle.write("\n\n---\n")

    # ------------------------------------------------------------
    # LangChain interop (kept for the existing ingestion path)
    # ------------------------------------------------------------

    @staticmethod
    def to_langchain_documents(result: ParseResult) -> list:
        from langchain_core.documents import Document

        return [
            Document(
                page_content=chunk.text,
                metadata={
                    "source": result.source_path,
                    "page_number": chunk.page_number,
                    "content_type": chunk.content_type.value,
                    "section_ref": chunk.section_ref,
                    "chunk_sha256": chunk.chunk_sha256,
                    **chunk.metadata,
                },
            )
            for chunk in result.chunks
        ]