"""
src/parsing/tables.py

pdfplumber table extraction.

V1 did `DataFrame(rows[1:], columns=rows[0])` unconditionally, which
silently corrupts any table whose header spans two rows or contains merged
cells — which describes most SLA credit tables and payment schedules. Here
the header is only promoted when it is actually a header, and the raw grid
is always preserved.

pdfplumber returns one grid per page region, which is not the same as one
table per table:

- boxes drawn around text (the Highlights boxes of an FDA label, a boxed
  warning) and empty layout grids (Instructions-for-Use step panels) come
  back as "tables" and are dropped;
- a table that runs over a page break comes back as two grids, which are
  joined (a repeated header on the second page is removed), and every row
  remembers the page it is printed on;
- adverse-reaction tables put a spanning header ("KEYTRUDA 200 mg every 3
  weeks") over sub-headers ("All Grades (%)", "Grades 3-4 (%)"); the two
  rows are combined into one header per column;
- each table gets its printed caption ("Table 3: ...") when it has one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
import pdfplumber
import pymupdf as fitz

from logger.custom_logger import CustomLogger
from src.core.models import TableRecord

logger = CustomLogger().get_logger(__name__)

Row = list[Optional[str]]
Grid = list[Row]

TABLE_CAPTION = re.compile(r"^\s*Table\s+(\d+[A-Za-z]?)\s*[:.]")
NUMERIC = re.compile(r"^[\s\d.,%()<>≥≤±+\-–/*]*\d[\s\d.,%()<>≥≤±+\-–/*]*$")

MIN_FILLED_SHARE = 0.25       # a grid with fewer filled cells is page layout, not data
CONTINUES_BOTTOM = 0.80       # a table ending below this share of the page height...
CONTINUES_TOP = 0.15          # ...continues in a table starting above this on the next page
MAX_CAPTION_CHARS = 300
STUB_HEADER = "Row"           # name for the unlabeled row-label column


@dataclass
class _Segment:
    """One pdfplumber grid on one page, before tables are joined."""

    page_number: int
    grid: Grid
    top: float                # share of page height
    bottom: float
    first_on_page: bool = False
    last_on_page: bool = False
    row_pages: list[int] = field(default_factory=list)
    caption: Optional[str] = None
    continued: bool = False   # same table as the previous grid, split differently by pdfplumber


class TableExtractor:
    """Extracts tables and preserves enough structure to query them later."""

    MAX_HEADER_CHARS = 60
    MAX_LABEL_CHARS = 160      # a wrapped label: "KEYTRUDA / 200 mg every 3 / weeks in / combination ..."
    MAX_HEADER_LINES = 10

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

        # Column names are short labels, though a narrow column wraps them
        # ("XARELTO / N=7111 / n (%/year)"). A cell with a long line is a data
        # row in a headerless table (e.g. a milestone schedule whose first row
        # is "Milestone #1: ... / Q3 2023").
        for value in values:
            if not TableExtractor._is_label(value):
                return False, "header row looks like data (long or numeric cell)"

        return True, None

    @staticmethod
    def _two_row_header(grid: Grid) -> Optional[list[str]]:
        """Column names from a spanning header row over a sub-header row.

        Row 0 has blank cells where a label spans several columns ("KEYTRUDA
        200 mg every 3 weeks" over "All Grades (%)" and "Grades 3-4 (%)");
        row 1 holds the sub-labels. The spanning label is carried right over
        its blank cells and joined with the sub-label below it. Returns None
        unless both rows look like labels and data follows.
        """
        if len(grid) < 3:
            return None
        raw = [c for c in grid[0] + grid[1] if c and c.strip()]
        top = [" ".join((c or "").split()) for c in grid[0]]
        sub = [" ".join((c or "").split()) for c in grid[1]]
        if len(top) != len(sub) or not any(top) or not any(sub):
            return None
        if not any(not v for v in top[1:]):          # nothing spans: not this shape
            return None
        if not all(TableExtractor._is_label(v) for v in raw):
            return None                               # numbers or prose: data, not labels
        if not any(v for v in sub[1:]):
            return None                               # row 1 is a data row with a label only

        spanned, carry = [], ""
        for i, value in enumerate(top):
            if value:
                carry = value
            spanned.append(value or (carry if i > 0 else ""))
        headers = [" — ".join(p for p in (a, b) if p) for a, b in zip(spanned, sub)]
        headers[0] = headers[0] or STUB_HEADER
        if not all(headers) or len(set(headers)) != len(headers):
            return None
        return headers

    @staticmethod
    def _looks_like_next_row(row: Row, following: Row) -> bool:
        """A header is unlike the row beneath it. "Milestone #1: ... | Q3 2023"
        over "Milestone #2: ... | Q4 2023" is two data rows: with digits
        masked, most columns start with the same word."""
        def shape(value: Optional[str]) -> str:
            words = re.sub(r"\d", "#", value or "").split()
            return words[0] if words else ""
        pairs = [(shape(a), shape(b)) for a, b in zip(row, following) if (a or "").strip() and (b or "").strip()]
        return bool(pairs) and sum(a == b for a, b in pairs) * 2 > len(pairs)

    @staticmethod
    def _is_label(value: Optional[str]) -> bool:
        """Short lines, not too many, not a number: a column label."""
        value = (value or "").strip()
        lines = [line.strip() for line in value.split("\n")]
        return (
            bool(value)
            and not NUMERIC.match(value)
            and len(" ".join(lines)) <= TableExtractor.MAX_LABEL_CHARS
            and len(lines) <= TableExtractor.MAX_HEADER_LINES
            and all(len(line) <= TableExtractor.MAX_HEADER_CHARS for line in lines)
        )

    @staticmethod
    def _stub_header(row: Row) -> Optional[list[str]]:
        """Column names from a header row whose only blank is the first cell.

        Clinical tables leave the corner above the row-label ("stub") column
        empty: ['', 'ELIQUIS N=9088 n (per 100 pt-year)', 'Warfarin N=9052 ...',
        'Hazard Ratio (95% CI)', 'P-value']. The other cells may wrap over
        several lines; they are joined into one line each.
        """
        values = [" ".join((c or "").split()) for c in row]
        if len(values) < 2 or values[0] or not all(TableExtractor._is_label(c) for c in row[1:]):
            return None
        if len(set(values[1:])) != len(values) - 1:
            return None
        return [STUB_HEADER] + values[1:]

    # ------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------

    def extract(self) -> list[TableRecord]:
        tables = self._join_continued(self._segments())

        records: list[TableRecord] = []
        per_page: dict[int, int] = {}
        for seg in tables:
            if len(seg.grid) < 2 and not seg.continued:
                continue          # a lone row ("Labeler -", an IFU step label) is not a table
            per_page[seg.page_number] = per_page.get(seg.page_number, 0) + 1
            caption = seg.caption
            if caption and seg.continued:
                caption = f"{caption} (continued)"
            record = self._build_record(
                seg.grid,
                seg.page_number,
                per_page[seg.page_number],
                row_pages=seg.row_pages,
                caption=caption,
            )
            if record is not None:
                records.append(record)
        return records

    def _segments(self) -> list[_Segment]:
        """Every data grid on every page, layout boxes dropped, each with the
        caption printed above it."""
        segments: list[_Segment] = []
        doc = fitz.open(str(self.pdf_path))
        try:
            with pdfplumber.open(str(self.pdf_path)) as pdf:
                previous_tail: list[str] = []     # captions below the last table of the previous page
                for page_index, page in enumerate(pdf.pages):
                    page_number = page_index + 1
                    try:
                        found = page.find_tables()
                    except Exception as exc:
                        logger.warning("table_extraction_failed", page_number=page_number, error=str(exc))
                        found = []
                    height = float(page.height) or 1.0
                    lines = _page_lines(doc[page_index]) if page_index < len(doc) else []
                    captions = [(r, t) for r, t in lines if TABLE_CAPTION.match(t)]
                    kept: list[_Segment] = []
                    floor = 0.0                    # bottom of the previous table on this page, in points
                    for table in found:
                        grid = self._clean_grid(table.extract() or [])
                        if self._is_layout(grid):
                            continue
                        _, top, _, bottom = table.bbox
                        above = [(top - r.y1, r) for r, t in captions if floor - 5 <= r.y1 <= top + 5]
                        caption = _caption_text(lines, min(above)[1], top) if above else None
                        if caption is None and not kept and top / height <= CONTINUES_TOP and previous_tail:
                            caption = previous_tail[-1]    # caption at the foot of the previous page
                        kept.append(_Segment(page_number, grid, top / height, bottom / height,
                                             row_pages=[page_number] * len(grid), caption=caption))
                        floor = bottom
                    previous_tail = [_caption_text(lines, r, float(page.height)) for r, t in captions if r.y0 >= floor]
                    if kept:
                        kept[0].first_on_page = True
                        kept[-1].last_on_page = True
                        segments.extend(kept)
        finally:
            doc.close()
        return segments

    @staticmethod
    def _is_layout(grid: Grid) -> bool:
        """A box around text or an empty layout grid, not a data table."""
        if not grid:
            return True
        cols = max(len(r) for r in grid)
        if cols <= 1:
            return True
        cells = [c for r in grid for c in r]
        filled = sum(1 for c in cells if c and str(c).strip())
        return filled == 0 or filled / max(len(cells), 1) < MIN_FILLED_SHARE

    def _join_continued(self, segments: list[_Segment]) -> list[_Segment]:
        """Join a table that runs over a page break into one.

        The continuation is the first grid at the top of the next page, with
        no caption of its own, after a table that reached the bottom of its
        page. With the same column count the rows are appended (dropping a
        header repeated on the new page); when pdfplumber split the columns
        differently the grid stays separate but is labelled as the same,
        continued table.
        """
        joined: list[_Segment] = []
        for seg in segments:
            prev = joined[-1] if joined else None
            continues = (
                prev is not None
                and seg.caption is None
                and prev.last_on_page
                and seg.first_on_page
                and prev.row_pages[-1] == seg.page_number - 1
                and prev.bottom >= CONTINUES_BOTTOM
                and seg.top <= CONTINUES_TOP
            )
            if not continues:
                joined.append(seg)
                continue
            if self._width(prev.grid) != self._width(seg.grid):
                seg.caption, seg.continued = prev.caption, True
                joined.append(seg)
                continue
            rows = seg.grid
            for n in (2, 1):
                if len(rows) > n and len(prev.grid) > n and rows[:n] == prev.grid[:n]:
                    rows = rows[n:]
                    break
            prev.grid = prev.grid + rows
            prev.row_pages = prev.row_pages + [seg.page_number] * len(rows)
            prev.bottom = seg.bottom
            prev.last_on_page = seg.last_on_page
        return joined

    @staticmethod
    def _width(grid: Grid) -> int:
        return max((len(r) for r in grid), default=0)

    def _build_record(
        self,
        grid: Grid,
        page_number: int,
        table_index: int,
        row_pages: Optional[list[int]] = None,
        caption: Optional[str] = None,
    ) -> Optional[TableRecord]:
        if not grid:
            return None

        cleaned = self._clean_grid(grid)
        if not cleaned or not any(any(row) for row in cleaned):
            return None
        width = self._width(cleaned)
        cleaned = [row + [None] * (width - len(row)) for row in cleaned]
        row_pages = row_pages or [page_number] * len(cleaned)
        # pdfplumber returns spacer rows with no text; they hide the header.
        kept = [i for i, row in enumerate(cleaned) if any(row)]
        cleaned, row_pages = [cleaned[i] for i in kept], [row_pages[i] for i in kept]

        usable, warning = self._header_is_usable(cleaned[0])
        if usable and len(cleaned) > 1 and self._looks_like_next_row(cleaned[0], cleaned[1]):
            usable, warning = False, "header row looks like data (same shape as the next row)"
        header_rows = 1 if usable else 0
        headers = [" ".join((c or "").split()) for c in cleaned[0]] if usable else []
        if not usable:
            spanned = self._two_row_header(cleaned)
            stub = None if spanned else self._stub_header(cleaned[0])
            if spanned:
                headers, header_rows, warning = spanned, 2, None
            elif stub and len(cleaned) > 1:
                headers, header_rows, warning = stub, 1, None

        body = cleaned[header_rows:]
        body_pages = row_pages[header_rows:]
        if headers:
            dataframe = pd.DataFrame(body, columns=headers)
        else:
            # Keep every row as data and use positional column names, so
            # nothing is lost to a bad header guess.
            dataframe = pd.DataFrame(cleaned, columns=[f"col_{i}" for i in range(width)])
            logger.info(
                "table_header_not_promoted",
                page_number=page_number,
                table_index=table_index,
                reason=warning,
            )

        label = None
        if caption:
            match = TABLE_CAPTION.match(caption)
            label = f"Table {match.group(1)}" if match else None

        return TableRecord(
            page_number=page_number,
            table_index=table_index,
            raw_table=cleaned,
            markdown=dataframe.to_markdown(index=False),
            csv=dataframe.to_csv(index=False),
            headers=headers,
            row_count=len(body),
            col_count=width,
            header_promoted=bool(headers),
            header_rows=header_rows,
            header_warning=warning,
            caption=caption,
            table_label=label,
            pages=sorted(set(row_pages)),
            row_pages=body_pages,
        )


def _page_lines(page: fitz.Page) -> list[tuple[fitz.Rect, str]]:
    """Every text line on the page, top to bottom."""
    lines = [
        (fitz.Rect(line["bbox"]), "".join(s["text"] for s in line["spans"]).strip())
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
    ]
    return sorted((x for x in lines if x[1]), key=lambda x: (round(x[0].y0), x[0].x0))


def _caption_text(lines: list[tuple[fitz.Rect, str]], start: fitz.Rect, until: float) -> str:
    """The caption opening at `start`, with its wrapped lines, down to `until`
    (the table's top edge, or the page bottom).

    A wrapped caption's last line is often a separate, centred text block
    ("... Nonvalvular Atrial Fibrillation in" / "AVERROES"); reading only the
    first line's block cut 44 of 174 label captions short, losing the trial
    name. Stops at the first vertical gap wider than a line, or another caption.
    """
    parts: list[str] = []
    bottom = None
    for rect, text in lines:
        if rect.y0 < start.y0 - 1 or rect.y1 > until + 1:
            continue
        if bottom is not None and (rect.y0 - bottom > rect.height or TABLE_CAPTION.match(text)):
            break
        parts.append(text)
        bottom = rect.y1 if bottom is None else max(bottom, rect.y1)
    return " ".join(" ".join(parts).split())[:MAX_CAPTION_CHARS]
