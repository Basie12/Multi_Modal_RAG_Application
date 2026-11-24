"""
src/parsing/ocr.py

Tesseract OCR. Slow and CPU-bound — this module exists separately from
text extraction because it scales on a different signal and is the single
largest cost in the ingestion pipeline.

The important behaviour here is `should_ocr`: V1 ran OCR on every page
unconditionally, including pages with perfectly good selectable text.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pytesseract
from PIL import Image

from config.settings import settings
from logger.custom_logger import CustomLogger

logger = CustomLogger().get_logger(__name__)

# Token shapes for `text_quality`.
_STRIP = "\"'.,;:!?()[]{}“”‘’«»"
_WORD = re.compile(r"[A-Za-z]+(?:['’\-/][A-Za-z]+)*")
_NUMBER = re.compile(r"[$€£]?\(?\d[\d,]*(?:\.\d+)*\)?(?:\(\w{1,3}\))*%?")
# Classic OCR confusions inside a word: "miIestone", "AGREEM_ENT".
_CONFUSED = re.compile(r"[a-z]I[a-z]|_")


_REAL_WORD = re.compile(r"[A-Za-z]{3,}")
MIN_WORDS_TO_KEEP = 3


def needs_ocr(selectable_text: str, min_chars: int) -> bool:
    """Whether a page's text layer is too thin to use, so OCR should replace it.

    Short is not the same as empty. A figure page's text layer is often just
    its caption ("Figure 21: Kaplan-Meier Curve for Overall Survival in
    KEYNOTE-B15", 65 chars): that caption is the only text saying what the
    figure is, while OCR of the plot is axis ticks and garbage. So a short
    layer is replaced only when it has no real words (blank, a page number,
    "Page 3 of 40"). The figure itself goes through the image path. Scanned
    pages are handled separately (see OcrRunner.prefer_ocr).
    min_chars <= 0 forces OCR everywhere (V1 behaviour, for A/B runs).
    """
    if min_chars <= 0:
        return True
    text = selectable_text.strip()
    if len(text) >= min_chars:
        return False
    return len(_REAL_WORD.findall(text)) < MIN_WORDS_TO_KEEP


def text_quality(text: str) -> float:
    """Share of tokens that look like real words or numbers (0..1).

    A cheap, dictionary-free proxy for OCR quality. It penalises what bad
    OCR produces: letters mixed with digits ("4tuand", "$I0,000,000",
    "E1 Segundo"), underscores ("CO_CIAL"), capital-I-for-l ("miIestone"),
    and stray symbols. It only makes sense for comparing two readings of
    the same page, not as an absolute score across documents.
    """
    tokens = [t.strip(_STRIP) for t in text.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return 0.0
    good = 0
    for token in tokens:
        if _WORD.fullmatch(token) and not _CONFUSED.search(token):
            good += 1
        elif _NUMBER.fullmatch(token):
            good += 1
    return good / len(tokens)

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
        extracted. A short layer with real words (a figure caption) is kept
        too; see needs_ocr. Set OCR_MIN_CHARS=0 to force OCR everywhere,
        which reproduces V1 behaviour for A/B measurement.
        """
        return needs_ocr(selectable_text, self.min_chars)

    @staticmethod
    def prefer_ocr(
        layer_text: str, ocr_text: str, margin: Optional[float] = None
    ) -> tuple[bool, float, float]:
        """On a scanned page, decide between its text layer and fresh OCR.

        Returns (use_ocr, layer_quality, ocr_quality). Tesseract on a 2x
        render usually beats an embedded scanner layer, and keeps printed
        lines intact, so it wins unless it scores clearly worse, came back
        much shorter (a failed or partial read), or failed outright.
        """
        margin = settings.ocr_quality_margin if margin is None else margin
        layer_q = text_quality(layer_text)
        if OcrRunner.is_failure_marker(ocr_text):
            return False, layer_q, 0.0
        ocr_q = text_quality(ocr_text)
        too_short = len(ocr_text.strip()) < 0.5 * len(layer_text.strip())
        return (not too_short and ocr_q >= layer_q - margin), layer_q, ocr_q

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
