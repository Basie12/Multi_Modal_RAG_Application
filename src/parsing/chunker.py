# -*- coding: utf-8 -*-
"""
src/parsing/chunker.py

Splits parsed content into retrievable chunks.

V1 had no chunking: one page produced one Document containing selectable
text AND OCR of the same page concatenated. That overflows the embedder's
window on dense pages and puts near-duplicate content in a single vector.

Here: OCR is a fallback rather than a supplement, splits prefer clause and
paragraph boundaries, and each chunk carries a contextual prefix.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, Optional

from config.settings import settings
from src.core.models import Chunk, ContentType, ImageRecord, PageRecord, TableRecord
from src.parsing.outline import (
    _norm,
    BOXED_WARNING,
    CONTENTS,
    FRONT_MATTER,
    HIGHLIGHTS,
    NAMED_SECTIONS,
    SectionOutline,
    highlights_heading,
)

NAMED_PARTS = {FRONT_MATTER, BOXED_WARNING, *NAMED_SECTIONS.values()}
FIGURE_OCR_CHARS = 600

# Fallback section headings, for a PDF without its own contents list:
# "7.", "7.3", "7.3.2", "Section 7.3", "Article IV".
#
# Bare numbers need a trailing "." or ")" (or a multi-level "7.3"), and Roman
# numerals need a keyword. Otherwise scanned/wrapped text produces false
# headings: "Milestone\n1 (Capability A-C)" -> "1", "Appendix\n2: Criteria" -> "2",
# "C. Within 30 days" -> "C", "i i System Requirements" -> "i".
SECTION_PATTERN = re.compile(
    r"^\s*(?:"
    r"(?i:Section|Article|Clause)\s+(\d+(?:\.\d+)*|[IVXLC]+)\s*[.)\-—:]*"
    r"|(\d+(?:\.\d+)+)\.?"
    r"|(\d+)[.)]"
    r")\s+"
)

PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def estimate_tokens(text: str) -> int:
    """Rough token count without a tokenizer dependency.

    ~4 characters per token holds well enough for English prose to size
    chunks. Swap for the real tokenizer when the embedder is fixed.
    """
    return max(1, len(text) // 4)


def hash_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def detect_section_ref(text: str) -> Optional[str]:
    """Pull a section reference from the start of a block, if present."""
    match = SECTION_PATTERN.match(text)
    if not match:
        return None
    return next(g for g in match.groups() if g is not None)


LEADING_REF = re.compile(r"^\s*(\(\d{1,2}(?:\.\d{1,2})?(?:\s*,\s*\d{1,2}(?:\.\d{1,2})?)*\))\s*")


def _attach_leading_refs(lines: list[str]) -> list[str]:
    """Move a cross-reference that opens a line ("(2.2) Ovarian cancer: ...")
    to the end of the line above: in the Highlights a reference closes the
    statement before it, and a chunk boundary must not separate the two."""
    out: list[str] = []
    for line in lines:
        match = LEADING_REF.match(line)
        if match and out and out[-1].strip():
            out[-1] = f"{out[-1].rstrip()} {match.group(1)}"
            line = line[match.end():]
            if not line.strip():
                continue
        out.append(line)
    return out


class Chunker:
    """Splits pages and tables into embedding-sized units."""

    def __init__(
        self,
        chunk_size_tokens: Optional[int] = None,
        overlap_ratio: Optional[float] = None,
        doc_title: str = "",
    ):
        self.chunk_size = chunk_size_tokens or settings.chunk_size_tokens
        self.overlap_ratio = (
            overlap_ratio
            if overlap_ratio is not None
            else settings.chunk_overlap_ratio
        )
        self.overlap_tokens = int(self.chunk_size * self.overlap_ratio)
        self.doc_title = doc_title
        self._counter = 0
        self.outline: Optional[SectionOutline] = None
        self._page_chunks: list[Chunk] = []    # from the last chunk_pages, for figure sections
        """The document's own contents list, when it has one (FDA labels). Set by
        chunk_pages; headings are then matched against it instead of a pattern."""

    def _heading(self, line: str) -> Optional[str]:
        """The section a line (or block) opens, or None."""
        first = line.strip().split("\n", 1)[0]
        if self.outline is not None:
            return self.outline.heading(first)
        return detect_section_ref(first)

    # ------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------

    def _segment(self, text: str, split_on_headings: bool = True) -> list[str]:
        """Break text into blocks at blank lines AND at clause headings.

        Splitting on blank lines alone is not enough: PyMuPDF often returns
        pages with single newlines between lines and no blank lines at all,
        which would collapse an entire page into one block and defeat both
        the size budget and clause detection.
        """
        blocks: list[str] = []
        for paragraph in PARAGRAPH_SPLIT.split(text):
            lines = [ln.strip() for ln in paragraph.splitlines() if ln.strip()]
            if not lines:
                continue

            current: list[str] = []
            for line in lines:
                # A numbered clause heading always opens a new block.
                if current and split_on_headings and self._heading(line):
                    blocks.append("\n".join(current))
                    current = []
                current.append(line)
            if current:
                blocks.append("\n".join(current))

        return blocks

    def _split_text(self, text: str, split_on_headings: bool = True) -> list[str]:
        """Group blocks into chunks, preferring clause boundaries.

        A block that opens a new numbered section always starts a new
        chunk, so an obligation is never split across two embeddings.
        """
        paragraphs = self._segment(text, split_on_headings)
        if not paragraphs:
            return []

        chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for paragraph in paragraphs:
            tokens = estimate_tokens(paragraph)
            starts_section = split_on_headings and self._heading(paragraph) is not None

            over_budget = current_tokens + tokens > self.chunk_size
            if current and (over_budget or (starts_section and current_tokens > 0)):
                chunks.append("\n\n".join(current))
                # Overlap only within a section: a new section must not open with
                # the previous section's last paragraph (that would put the
                # heading mid-chunk and give the chunk the wrong section).
                current = self._overlap_tail(current) if over_budget and not starts_section else []
                current_tokens = sum(estimate_tokens(p) for p in current)

            # A single oversized paragraph is split on sentence boundaries.
            if tokens > self.chunk_size:
                if current:
                    chunks.append("\n\n".join(current))
                    current, current_tokens = [], 0
                chunks.extend(self._split_long_paragraph(paragraph))
                continue

            current.append(paragraph)
            current_tokens += tokens

        if current:
            chunks.append("\n\n".join(current))

        return chunks

    def _overlap_tail(self, paragraphs: list[str]) -> list[str]:
        """Carry the last paragraphs forward, up to the overlap budget."""
        tail: list[str] = []
        total = 0
        for paragraph in reversed(paragraphs):
            tokens = estimate_tokens(paragraph)
            if total + tokens > self.overlap_tokens:
                break
            tail.insert(0, paragraph)
            total += tokens
        return tail

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        # Not before "(2.2)": a label's cross-reference belongs to the sentence it ends.
        sentences = re.split(r"(?<=[.!?])\s+(?!\(\d)", paragraph)
        chunks: list[str] = []
        current: list[str] = []
        total = 0

        for sentence in sentences:
            tokens = estimate_tokens(sentence)
            if current and total + tokens > self.chunk_size:
                chunks.append(" ".join(current))
                current, total = [], 0
            current.append(sentence)
            total += tokens

        if current:
            chunks.append(" ".join(current))
        return chunks

    # ------------------------------------------------------------
    # Chunk construction
    # ------------------------------------------------------------

    def _contextual_prefix(self, page_number: int, section_ref: Optional[str]) -> str:
        """Prepended before embedding. Cheap, and improves clause-level recall."""
        parts = [p for p in (self.doc_title, f"p. {page_number}") if p]
        if section_ref:
            # Numbered sections read "§ 5.2"; named parts ("Highlights",
            # "Medication Guide") read as themselves.
            parts.append(section_ref if section_ref in NAMED_PARTS else f"§ {section_ref}")
        return " — ".join(parts)

    def _make_chunk(
        self,
        text: str,
        page_number: int,
        content_type: ContentType,
        metadata: Optional[dict] = None,
        section_ref: Optional[str] = None,
    ) -> Chunk:
        prefix = self._contextual_prefix(page_number, section_ref)
        metadata = dict(metadata or {})
        top = (section_ref or "").split(".")[0]
        if self.outline is not None and top in self.outline.titles:
            # The label's own title for the top-level section ("contraindications"
            # for § 4), so retrieval can tell when a question names it.
            metadata.setdefault("section_title", self.outline.titles[top])
        body = f"{prefix}\n\n{text}" if prefix else text

        chunk = Chunk(
            chunk_no=self._counter,
            page_number=page_number,
            content_type=content_type,
            text=body,
            token_estimate=estimate_tokens(body),
            chunk_sha256=hash_text(text),  # hash the content, not the prefix
            section_ref=section_ref,
            metadata=metadata or {},
        )
        self._counter += 1
        return chunk

    # ------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------

    def chunk_pages(self, pages: Iterable[PageRecord]) -> list[Chunk]:
        """Chunk every page, labelling each chunk with the section it belongs to.

        A chunk that opens with a heading takes that section; any other chunk
        inherits the section in force, across chunk and page boundaries, so a
        clause continued on the next page still cites its section. When the
        document lists its own contents (FDA labels), only listed headings
        count. The contents list itself is not chunked (it is a list of
        headings, already used as the outline), and the Highlights are
        chunked by their own headings under the section "Highlights", each
        chunk recording the sections it summarises ("see_sections").
        """
        pages = list(pages)
        self.outline = SectionOutline.from_pages(pages)

        chunks: list[Chunk] = []
        current_section: Optional[str] = None
        highlights_part: Optional[str] = None     # Highlights heading in force, across pages
        for page in pages:
            text = page.effective_text  # selectable OR ocr, never both
            if not text.strip():
                continue

            content_type = (
                ContentType.PAGE_OCR if page.text_source == "ocr" else ContentType.TEXT
            )
            meta = {"ocr_applied": page.ocr_applied, "text_source": page.text_source}
            parts = (
                self.outline.split_page(page.page_number, text)
                if self.outline is not None
                else [(text, "body")]
            )
            for part, kind in parts:
                if kind == CONTENTS:
                    continue        # a list of headings: the outline, not evidence
                if kind == HIGHLIGHTS:
                    for heading, piece in self._highlights_pieces(part, highlights_part):
                        highlights_part = heading
                        chunks.append(
                            self._make_chunk(
                                piece,
                                page.page_number,
                                content_type,
                                {**meta, "highlights_part": heading,
                                 "section_title": _norm(heading) if heading else None,
                                 "see_sections": self.outline.cross_refs(piece)},
                                section_ref=FRONT_MATTER,
                            )
                        )
                    continue
                for piece in self._split_text(part):
                    section = self._heading(piece) or current_section
                    current_section = section
                    chunks.append(
                        self._make_chunk(piece, page.page_number, content_type, meta, section_ref=section)
                    )
        self._page_chunks = chunks
        return chunks

    def _highlights_pieces(
        self, text: str, heading: Optional[str]
    ) -> list[tuple[Optional[str], str]]:
        """Highlights text as (heading, chunk text), split at its own headings.

        Each part ("DOSAGE AND ADMINISTRATION", "WARNINGS AND PRECAUTIONS")
        is chunked on its own; a chunk that does not open with its heading
        (the part ran over the size budget or onto the next page) is given
        "<HEADING> (continued)" so it still says what it summarises.
        """
        parts: list[tuple[Optional[str], list[str]]] = [(heading, [])]
        for line in _attach_leading_refs(text.splitlines()):
            opened = highlights_heading(line)
            if opened:
                parts.append((opened, []))
            parts[-1][1].append(line)

        pieces: list[tuple[Optional[str], str]] = []
        for name, lines in parts:
            for piece in self._split_text("\n".join(lines), split_on_headings=False):
                if name and highlights_heading(piece.split("\n", 1)[0]) != name:
                    piece = f"{name} (continued)\n{piece}"
                pieces.append((name, piece))
        return pieces

    def _section_at(self, page_number: int, caption: Optional[str] = None) -> Optional[str]:
        """Section of the text chunk printing `caption`, else the section in
        force at the end of `page_number` (from the last chunk_pages call)."""
        if caption:
            needle = " ".join(caption.split())[:50]
            for chunk in self._page_chunks:
                if needle in " ".join(chunk.text.split()):
                    return chunk.section_ref
        before = [c for c in self._page_chunks if c.page_number <= page_number]
        return before[-1].section_ref if before else None

    def chunk_figures(self, images: Iterable[ImageRecord]) -> list[Chunk]:
        """One image chunk per numbered figure.

        Retrieval matches the printed caption plus the figure's OCR text;
        generation receives the rendered figure itself (metadata image_uri). The chunk takes the
        section of the text where its caption is printed, so a figure pushed
        onto the next page still cites the right section.
        """
        chunks: list[Chunk] = []
        for image in images:
            if not image.is_figure:
                continue
            page = image.pages[0]
            continued = " (continued)" if image.figure_continued else ""
            text = f"FIGURE{continued}: {image.caption}"
            # The caption says what the figure is; the figure's own OCR text
            # adds what it contains ("Number at Risk", arm names, the
            # interacting drugs of a forest plot), so questions about its
            # content find it too. OCR numbers are unreliable; the model reads
            # them from the image itself.
            ocr = " ".join(image.ocr_text.split())
            if ocr and not ocr.startswith("[OCR_"):
                text += f"\nText in the figure (OCR, may be inaccurate): {ocr[:FIGURE_OCR_CHARS]}"
            chunks.append(
                self._make_chunk(
                    text,
                    page,
                    ContentType.IMAGE,
                    {
                        "image_uri": image.figure_path,
                        "figure": image.figure_label,
                        "image_sha256": image.image_sha256,
                    },
                    section_ref=self._section_at(page, image.caption),
                )
            )
        return chunks

    def chunk_tables(self, tables: Iterable[TableRecord]) -> list[Chunk]:
        """Summary chunk per table, plus row groups for large ones.

        The summary is what retrieval matches on; the row groups make
        specific lookups land on the right rows. Both carry the printed
        caption ("Table 3: ...") and the section the table sits in, and each
        row group cites the page its rows are printed on, so a table running
        over a page break cites the second page for the rows found there.
        """
        chunks: list[Chunk] = []

        for table in tables:
            header_line = (
                ", ".join(table.headers)
                if table.headers
                else f"{table.col_count} unlabeled columns"
            )
            title = self._table_title(table)
            section = self._section_at(table.page_number, table.caption)
            meta = {
                "table_index": table.table_index,
                "table_label": table.table_label,
                "pages": table.pages or [table.page_number],
            }
            summary = (
                f"{title}\n"
                f"Columns: {header_line}\n"
                f"Rows: {table.row_count}"
            )
            if not table.is_large:
                summary += f"\n\n{table.markdown}"

            chunks.append(
                self._make_chunk(
                    summary,
                    table.page_number,
                    ContentType.TABLE_SUMMARY,
                    {**meta, "row_count": table.row_count, "header_promoted": table.header_promoted},
                    section_ref=section,
                )
            )

            if table.is_large:
                chunks.extend(self._row_groups(table, title, section, meta))

        return chunks

    @staticmethod
    def _table_title(table: TableRecord) -> str:
        pages = table.pages or [table.page_number]
        where = f"page {pages[0]}" if len(pages) == 1 else f"pages {pages[0]}-{pages[-1]}"
        if table.caption:
            return f"TABLE ({where}): {table.caption}"
        return f"TABLE ({where}, #{table.table_index})"

    def _row_groups(
        self,
        table: TableRecord,
        title: str,
        section: Optional[str],
        meta: dict,
        window: int = 10,
    ) -> list[Chunk]:
        """Groups of rows with the header repeated, so lookups hit rows.

        A group holds at most `window` rows and at most chunk_size tokens,
        and never spans a page break, so it cites one page.
        """
        body = table.body
        header = table.headers or [f"col_{i}" for i in range(table.col_count)]
        head = [" | ".join(header), " | ".join("---" for _ in header)]
        budget = max(self.chunk_size - estimate_tokens(title + "\n".join(head)), 1)

        groups: list[tuple[int, list[str]]] = []      # (first row index, lines)
        tokens = 0
        for i, row in enumerate(body):
            line = " | ".join(" ".join((c or "").split()) for c in row)
            cost = estimate_tokens(line)
            if groups:
                first, lines = groups[-1]
                same_page = table.page_of_row(i) == table.page_of_row(first)
                if len(lines) < window and same_page and tokens + cost <= budget:
                    lines.append(line)
                    tokens += cost
                    continue
            groups.append((i, [line]))
            tokens = cost

        chunks: list[Chunk] = []
        for first, lines in groups:
            page = table.page_of_row(first)
            row_start, row_end = first + 1, first + len(lines)
            chunks.append(
                self._make_chunk(
                    f"{title} — rows {row_start}-{row_end} (page {page})\n\n"
                    + "\n".join(head + lines),
                    page,
                    ContentType.TABLE_ROWS,
                    {**meta, "row_start": row_start, "row_end": row_end},
                    section_ref=section,
                )
            )
        return chunks