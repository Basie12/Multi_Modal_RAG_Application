# -*- coding: utf-8 -*-
"""
src/parsing

PDF parsing, split by cost profile rather than by file type — text
extraction is cheap, OCR is CPU-bound, image enrichment is rate-limited,
and each needs to scale on its own signal once workers arrive in Phase 3.

    from src.parsing import ComplexPDFParser

    parser = ComplexPDFParser("data/NASA_SpaceX_CCSC2_Space_Act_Agreement_2023.pdf")
    result = parser.parse()
    print(result.summary())
"""

from src.parsing.chunker import Chunker
from src.parsing.images import ImageExtractor
from src.parsing.ocr import OcrRunner
from src.parsing.page_text import PageTextExtractor
from src.parsing.pipeline import ComplexPDFParser
from src.parsing.tables import TableExtractor

__all__ = [
    "ComplexPDFParser",
    "PageTextExtractor",
    "OcrRunner",
    "ImageExtractor",
    "TableExtractor",
    "Chunker",
]