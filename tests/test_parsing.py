"""Clause-heading detection in the chunker."""

import pytest

from src.parsing.chunker import detect_section_ref


@pytest.mark.parametrize(
    "text, expected",
    [
        ("ARTICLE 1. AUTHORITY", "1"),
        ("ARTICLE 2.: PURPOSE", "2"),  # OCR quirk in the COTS scan
        ("Article IV Term", "IV"),
        ("Section 7.3 Notices", "7.3"),
        ("8. NONEXCLUSIVITY", "8"),
        ("7.3 Term", "7.3"),
        ("7.3.2. Renewal", "7.3.2"),
        ("12) Termination", "12"),
    ],
)
def test_real_headings(text, expected):
    assert detect_section_ref(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "1 (Capability A-C) meets its corresponding acceptance criteria",  # wrapped "Milestone 1"
        "2: SpaceX Milestones and Success Criteria",  # wrapped "Appendix 2:"
        "C. Within 30 days of commencement",  # sub-item letter, not Roman 100
        "i i System Requirements Review",  # OCR noise, not Roman 1
        "2006 program, SpaceX shall host",
        "(1) The Government's obligation",
    ],
)
def test_false_headings_rejected(text):
    assert detect_section_ref(text) is None
