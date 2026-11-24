# -*- coding: utf-8 -*-
"""
src/parsing/outline.py

A document's own table of contents, used as the whitelist for section
headings.

A bare numeric pattern cannot tell a heading from data. In FDA prescribing
information "5.1 (4.9, 6.0)" is a median with its confidence interval,
"0.69 (0.52, 0.90)" is a hazard ratio and "2.5 mg, yellow, round" is a tablet
description; all of them start a line with a section-shaped number. Labels
list their real sections up front ("FULL PRESCRIBING INFORMATION: CONTENTS"),
so a line is a heading only when its number is in that list AND its text
starts like the listed title.

Documents without such a list (contracts) get no outline, and the chunker
falls back to its numeric pattern.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from src.core.models import PageRecord

CONTENTS_MARKER = "FULL PRESCRIBING INFORMATION: CONTENTS"
BODY_MARKER = re.compile(r"^\s*FULL PRESCRIBING INFORMATION\s*$", re.M)
# Contents entries start with a capital ("2.5 Converting from or to ELIQUIS"); this keeps
# interleaved Highlights text such as "5 mg twice daily" out of the outline.
ENTRY = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2})?)\s+([A-Z][^\n]{2,})$", re.M)

# Unnumbered parts of a label that follow section 17 and must not inherit it.
NAMED_SECTIONS = {
    "MEDICATION GUIDE": "Medication Guide",
    "PATIENT INFORMATION": "Patient Information",
    "INSTRUCTIONS FOR USE": "Instructions for Use",
    "PACKAGE LABEL.PRINCIPAL DISPLAY PANEL": "Package Label",
    "PRINCIPAL DISPLAY PANEL": "Package Label",
}

FRONT_MATTER = "Highlights"
BOXED_WARNING_PART = "BOXED WARNING"

# The headings that divide the Highlights, in capitals on their own line.
HIGHLIGHTS_HEADINGS = {
    "RECENT MAJOR CHANGES",
    "INDICATIONS AND USAGE",
    "DOSAGE AND ADMINISTRATION",
    "DOSAGE FORMS AND STRENGTHS",
    "CONTRAINDICATIONS",
    "WARNINGS AND PRECAUTIONS",
    "ADVERSE REACTIONS",
    "DRUG INTERACTIONS",
    "USE IN SPECIFIC POPULATIONS",
}

# Highlights statements end with the sections they summarise: "(2.1)", "(1.3, 1.4, 1.5)", "(3)".
CROSS_REF = re.compile(r"\((\d{1,2}(?:\.\d{1,2})?(?:\s*,\s*\d{1,2}(?:\.\d{1,2})?)*)\)")

HIGHLIGHTS, CONTENTS, BODY = "highlights", "contents", "body"
BOXED_WARNING = "Boxed Warning"
PREFIX_CHARS = 18


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


@dataclass
class SectionOutline:
    """Section numbers and titles from a document's contents list."""

    titles: dict[str, str] = field(default_factory=dict)
    """Section number -> normalised title as listed in the contents."""
    body_start_page: int = 1
    """First page of the full prescribing information; earlier pages are front matter."""
    contents_page: int = 1
    """Page where the contents list starts; the Highlights come before it."""

    @classmethod
    def from_pages(cls, pages: Iterable[PageRecord]) -> Optional["SectionOutline"]:
        """Build the outline, or None when the document has no contents list."""
        pages = list(pages)
        texts = [(p.page_number, p.effective_text or "") for p in pages]

        contents_page = next((n for n, t in texts if CONTENTS_MARKER in t), None)
        if contents_page is None:
            return None
        body_page = next(
            (n for n, t in texts if n >= contents_page and BODY_MARKER.search(t)), None
        )
        if body_page is None:
            return None

        titles: dict[str, str] = {}
        for n, text in texts:
            if not contents_page <= n <= body_page:
                continue
            if n == body_page:                       # contents may run onto the body's first page
                text = text[: BODY_MARKER.search(text).start()]
            for number, title in ENTRY.findall(text):
                titles.setdefault(number, _norm(title))
        if not titles:
            return None
        return cls(titles=titles, body_start_page=body_page, contents_page=contents_page)

    def heading(self, line: str) -> Optional[str]:
        """The section a line opens, or None if it is not a listed heading."""
        stripped = line.strip()
        named = NAMED_SECTIONS.get(stripped.upper())
        if named:
            return named
        if stripped.startswith("WARNING:") and stripped[:40].upper() == stripped[:40]:
            return BOXED_WARNING

        match = re.match(r"^(\d{1,2}(?:\.\d{1,2})?)\s+(\S.*)$", stripped)
        if not match:
            return None
        number, rest = match.groups()
        title = self.titles.get(number)
        if not title:
            return None
        # Titles wrap differently in the contents and the body, so compare a prefix.
        size = min(PREFIX_CHARS, len(title))
        return number if _norm(rest)[:size] == title[:size] else None

    def is_front_matter(self, page_number: int) -> bool:
        return page_number < self.body_start_page

    def split_page(self, page_number: int, text: str) -> list[tuple[str, str]]:
        """A page's text as (text, part) pieces, part being HIGHLIGHTS, CONTENTS or BODY.

        The Highlights end where "FULL PRESCRIBING INFORMATION: CONTENTS"
        begins, and the contents list can run onto the top of the body's
        first page, above the "FULL PRESCRIBING INFORMATION" line.
        """
        if page_number > self.body_start_page:
            return [(text, BODY)]

        pieces: list[tuple[str, str]] = []
        rest = text
        if page_number < self.contents_page:
            return [(text, HIGHLIGHTS)]
        if page_number == self.contents_page:
            at = rest.find(CONTENTS_MARKER)
            if at >= 0:
                pieces.append((rest[:at], HIGHLIGHTS))
                rest = rest[at:]
        if page_number == self.body_start_page:
            marker = BODY_MARKER.search(rest)
            if marker:
                pieces += [(rest[: marker.start()], CONTENTS), (rest[marker.start():], BODY)]
                return [(t, k) for t, k in pieces if t.strip()]
        pieces.append((rest, CONTENTS))
        return [(t, k) for t, k in pieces if t.strip()]

    def cross_refs(self, text: str) -> list[str]:
        """Listed sections a Highlights statement points to, in order, once each."""
        refs: list[str] = []
        for group in CROSS_REF.findall(text):
            for number in re.split(r"\s*,\s*", group):
                if number in self.titles and number not in refs:
                    refs.append(number)
        return refs


def highlights_heading(line: str) -> Optional[str]:
    """The Highlights part a line opens ("DOSAGE AND ADMINISTRATION"), or None."""
    stripped = " ".join(line.split())
    if stripped.upper() == stripped and stripped in HIGHLIGHTS_HEADINGS:
        return stripped
    if stripped.startswith("WARNING:") and stripped[:40].upper() == stripped[:40]:
        return BOXED_WARNING_PART
    return None
