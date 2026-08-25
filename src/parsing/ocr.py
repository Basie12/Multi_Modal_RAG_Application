# -*- coding: utf-8 -*-
"""
src/parsing/ocr.py

Tesseract OCR. Slow and CPU-bound — this module exists separately from
text extraction because it scales on a different signal and is the single
largest cost in the ingestion pipeline.

The important behaviour here is `should_ocr`: V1 ran OCR on every page
unconditionally, including pages with perfectly good selectable text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytesseract
from PIL import Image

from config.settings import settings
from logger.custom_logger import CustomLogger

logger = CustomLogger().get_logger(__name__)


class OcrRunner:
    """Runs Tesseract, and decides when not to."""

    def __init__(
        self,
        tesseract_cmd: Optional[str] = None,
        language: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        min_chars: Optional[int] = None,
    ):
        self.language = language or settings.ocr_language
        self.timeout_seconds = timeout_seconds or settings.ocr_timeout_seconds
        self.min_chars = (
            min_chars if min_chars is not None else settings.ocr_min_chars
        )
        self._configure(tesseract_cmd or settings.resolved_tesseract_cmd)

    @staticmethod
    def _configure(cmd: Optional[str]) -> None:
        """Point pytesseract at the binary. Fails at startup, not mid-run."""
        if not cmd:
            raise FileNotFoundError(
                "Tesseract not found. Set TESSERACT_CMD in .env, or install "
                "it (macOS: brew install tesseract)."
            )
        if not Path(cmd).exists():
            raise FileNotFoundError(f"Tesseract binary not found at: {cmd}")
        pytesseract.pytesseract.tesseract_cmd = cmd

    # ------------------------------------------------------------
    # The gate
    # ------------------------------------------------------------

    def should_ocr(self, selectable_text: str) -> bool:
        """Whether a page needs OCR at all.

        A page with substantial selectable text is digital-native; running
        Tesseract on it burns CPU to produce a worse copy of text already
        extracted. Set OCR_MIN_CHARS=0 to force OCR everywhere, which
        reproduces V1 behaviour for A/B measurement.
        """
        if self.min_chars <= 0:
            return True
        return len(selectable_text.strip()) < self.min_chars

    # ------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------

    def run(self, image_path: str | Path) -> str:
        """OCR an image file. Returns a marker rather than raising, so one
        bad page degrades the document to `partial` instead of failing it."""
        try:
            with Image.open(image_path) as image:
                text = pytesseract.image_to_string(
                    image,
                    lang=self.language,
                    timeout=self.timeout_seconds,
                )
            return text.strip()

        except RuntimeError as exc:  # pytesseract raises this on timeout
            logger.warning(
                "ocr_timeout",
                image_path=str(image_path),
                timeout_seconds=self.timeout_seconds,
            )
            return f"[OCR_TIMEOUT after {self.timeout_seconds}s: {exc}]"

        except Exception as exc:
            logger.warning(
                "ocr_failed", image_path=str(image_path), error=str(exc)
            )
            return f"[OCR_FAILED: {exc}]"

    def run_on_bytes(self, image_bytes: bytes, hint: str = "") -> str:
        """OCR raw bytes without a round trip through disk."""
        import io

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                text = pytesseract.image_to_string(
                    image, lang=self.language, timeout=self.timeout_seconds
                )
            return text.strip()
        except Exception as exc:
            logger.warning("ocr_failed", hint=hint, error=str(exc))
            return f"[OCR_FAILED: {exc}]"

    @staticmethod
    def is_failure_marker(text: str) -> bool:
        """Detect the markers above so they never reach an embedding."""
        return text.startswith(("[OCR_FAILED", "[OCR_TIMEOUT", "[OCR_SKIPPED"))
