"""
src/parsing/tables.py

pdfplumber table extraction.

V1 did `DataFrame(rows[1:], columns=rows[0])` unconditionally, which
silently corrupts any table whose header spans two rows or contains merged
cells — which describes most SLA credit tables and payment schedules. Here
the header is only promoted when it is actually a header, and the raw grid
is always preserved.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import pdfplumber

from logger.custom_logger import CustomLogger
from src.core.models import TableRecord

logger = CustomLogger().get_logger(__name__)

Row = list[Optional[str]]
Grid = list[Row]


class TableExtractor:
    """Extracts tables and preserves enough structure to query them later."""

    MAX_HEADER_CHARS = 60

    def __init__(self, pdf_path: str | Path):
        self.pdf_path = Path(pdf_path)

    # ------------------------------------------------------------
    # Header analysis
    # ------------------------------------------------------------

    @staticmethod
    def _clean_grid(grid: Grid) -> Grid:
        cleaned: Grid = []
        for row in grid:
            cleaned.append(
                [cell.strip() if isinstance(cell, str) else cell for cell in row]
            )
        return cleaned

    @staticmethod
    def _header_is_usable(row: Row) -> tuple[bool, Optional[str]]:
        """Decide whether row 0 can serve as column names.

        Returns (usable, warning). A header fails when it has blanks
        (typical of merged cells spanning a second header row) or repeated
        labels (which pandas would silently disambiguate).
        """
        values = [(c or "").strip() for c in row]

        if not any(values):
            return False, "header row is empty"

        blanks = sum(1 for v in values if not v)
        if blanks:
            return False, (
                f"header row has {blanks} blank cell(s) — likely a merged or "
                "multi-row header"
            )

        non_empty = [v for v in values if v]
        if len(set(non_empty)) != len(non_empty):
            return False, "header row has duplicate labels"

        # Column names are short labels. A multi-line or long first cell is
        # a data row in a headerless table (e.g. a milestone schedule whose
        # first row is "Milestone #1: ... / Q3 2023").
        if any("\n" in v or len(v) > TableExtractor.MAX_HEADER_CHARS for v in values):
            return False, "header row looks like data (multi-line or long cell)"

        return True, None

    # ------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------

    def extract(self) -> list[TableRecord]:
        records: list[TableRecord] = []

        with pdfplumber.open(str(self.pdf_path)) as pdf:
            for page_index, page in enumerate(pdf.pages):
                page_number = page_index + 1

                try:
                    tables = page.extract_tables() or []
                except Exception as exc:
                    logger.warning(
                        "table_extraction_failed",
                        page_number=page_number,
                        error=str(exc),
                    )
                    continue

                for table_index, grid in enumerate(tables, start=1):
                    record = self._build_record(grid, page_number, table_index)
                    if record is not None:
                        records.append(record)

        return records

    def _build_record(
        self, grid: Grid, page_number: int, table_index: int
    ) -> Optional[TableRecord]:
        if not grid:
            return None

        cleaned = self._clean_grid(grid)
        if not cleaned or not any(any(row) for row in cleaned):
            return None

        usable, warning = self._header_is_usable(cleaned[0])

        if usable:
            headers = [(c or "").strip() for c in cleaned[0]]
            body = cleaned[1:]
            dataframe = pd.DataFrame(body, columns=headers)
        else:
            # Keep every row as data and use positional column names, so
            # nothing is lost to a bad header guess.
            headers = []
            body = cleaned
            dataframe = pd.DataFrame(
                cleaned, columns=[f"col_{i}" for i in range(len(cleaned[0]))]
            )
            logger.info(
                "table_header_not_promoted",
                page_number=page_number,
                table_index=table_index,
                reason=warning,
            )

        return TableRecord(
            page_number=page_number,
            table_index=table_index,
            raw_table=cleaned,
            markdown=dataframe.to_markdown(index=False),
            csv=dataframe.to_csv(index=False),
            headers=headers,
            row_count=len(body),
            col_count=len(cleaned[0]) if cleaned else 0,
            header_promoted=usable,
            header_warning=warning,
        )
