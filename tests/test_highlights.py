"""The Highlights of an FDA label: chunked by their own headings, with the
sections they summarise; the contents list is not chunked at all.

The text is shaped like the Eliquis and Keytruda Highlights (abridged).
"""

from src.core.models import PageRecord
from src.parsing.chunker import Chunker, _attach_leading_refs
from src.parsing.outline import BODY, CONTENTS, HIGHLIGHTS, SectionOutline, highlights_heading

HIGHLIGHTS_P1 = """DRUGX- drugx tablet, film coated
HIGHLIGHTS OF PRESCRIBING INFORMATION
These highlights do not include all the information needed to use DRUGX safely.
WARNING: (A) PREMATURE DISCONTINUATION OF DRUGX INCREASES THE RISK OF
THROMBOTIC EVENTS
Premature discontinuation increases the risk of thrombotic events. (2.5, 5.1)
INDICATIONS AND USAGE
DRUGX is a factor Xa inhibitor indicated:
• to reduce the risk of stroke in nonvalvular atrial fibrillation. (1.1)
DOSAGE AND ADMINISTRATION
• The recommended dose is 5 mg orally twice daily. (2.1)"""

HIGHLIGHTS_P2 = """• Treatment of DVT: 10 mg twice daily for 7 days. (2.1)
CONTRAINDICATIONS
• Active pathological bleeding. (4)
WARNINGS AND PRECAUTIONS
• DRUGX can cause serious, potentially fatal, bleeding. (5.2)
FULL PRESCRIBING INFORMATION: CONTENTS*
1 INDICATIONS AND USAGE
1.1 Reduction of Risk of Stroke
2 DOSAGE AND ADMINISTRATION
2.1 Recommended Dose
2.5 Converting from or to DRUGX
4 CONTRAINDICATIONS
5 WARNINGS AND PRECAUTIONS
5.1 Increased Risk of Thrombotic Events
5.2 Bleeding"""

BODY_TEXT = """FULL PRESCRIBING INFORMATION
1 INDICATIONS AND USAGE
1.1 Reduction of Risk of Stroke
DRUGX is indicated to reduce the risk of stroke.
2 DOSAGE AND ADMINISTRATION
2.1 Recommended Dose
The recommended dose is 5 mg taken orally twice daily."""


def _pages(*texts):
    return [PageRecord(page_number=i + 1, text=t, char_count=len(t), has_selectable_text=True)
            for i, t in enumerate(texts)]


LABEL = _pages(HIGHLIGHTS_P1, HIGHLIGHTS_P2, BODY_TEXT)


def _chunks():
    return Chunker(doc_title="drugx").chunk_pages(LABEL)


def test_page_parts():
    outline = SectionOutline.from_pages(LABEL)
    assert outline.contents_page == 2 and outline.body_start_page == 3
    assert [k for _, k in outline.split_page(1, HIGHLIGHTS_P1)] == [HIGHLIGHTS]
    assert [k for _, k in outline.split_page(2, HIGHLIGHTS_P2)] == [HIGHLIGHTS, CONTENTS]
    assert [k for _, k in outline.split_page(3, BODY_TEXT)] == [BODY]


def test_contents_list_is_not_chunked():
    texts = [c.text for c in _chunks()]
    assert not any("2.5 Converting from or to DRUGX" in t for t in texts)
    assert not any("FULL PRESCRIBING INFORMATION: CONTENTS" in t for t in texts)


def test_highlights_are_chunked_by_their_own_headings():
    front = [c for c in _chunks() if c.section_ref == "Highlights"]
    parts = [c.metadata["highlights_part"] for c in front]
    assert parts == [None, "BOXED WARNING", "INDICATIONS AND USAGE", "DOSAGE AND ADMINISTRATION",
                     "DOSAGE AND ADMINISTRATION", "CONTRAINDICATIONS", "WARNINGS AND PRECAUTIONS"]
    by_part = {c.metadata["highlights_part"]: c for c in front}
    assert "Active pathological bleeding" in by_part["CONTRAINDICATIONS"].text
    assert "bleeding" not in by_part["INDICATIONS AND USAGE"].text


def test_a_part_continued_on_the_next_page_keeps_its_heading():
    second = [c for c in _chunks() if c.page_number == 2 and c.section_ref == "Highlights"][0]
    body = second.text.split("\n\n", 1)[1]
    assert body.startswith("DOSAGE AND ADMINISTRATION (continued)\n")
    assert "10 mg twice daily for 7 days" in body


def test_highlights_record_the_sections_they_summarise():
    by_part = {c.metadata["highlights_part"]: c for c in _chunks() if c.section_ref == "Highlights"}
    assert by_part["BOXED WARNING"].metadata["see_sections"] == ["2.5", "5.1"]
    assert by_part["WARNINGS AND PRECAUTIONS"].metadata["see_sections"] == ["5.2"]
    assert by_part[None].metadata["see_sections"] == []


def test_body_sections_are_unchanged():
    chunks = _chunks()
    section = {n: next(c.section_ref for c in chunks if n in c.text)
               for n in ("indicated to reduce the risk of stroke", "taken orally twice daily")}
    assert section == {"indicated to reduce the risk of stroke": "1.1", "taken orally twice daily": "2.1"}


def test_highlights_headings():
    assert highlights_heading("DOSAGE AND ADMINISTRATION") == "DOSAGE AND ADMINISTRATION"
    assert highlights_heading("WARNING: SPINAL/EPIDURAL HEMATOMA") == "BOXED WARNING"
    assert highlights_heading("Dosage and Administration (2)") is None     # a Recent Major Changes entry
    assert highlights_heading("2 DOSAGE AND ADMINISTRATION") is None       # a body heading


def test_a_cross_reference_stays_with_the_statement_it_closes():
    lines = ["Ovarian cancer: 200 mg every 3 weeks.", "(2.2) Administer as an infusion.", "(2.4)"]
    assert _attach_leading_refs(lines) == [
        "Ovarian cancer: 200 mg every 3 weeks. (2.2)",
        "Administer as an infusion. (2.4)",
    ]
    chunker = Chunker(doc_title="x", chunk_size_tokens=12)
    pieces = chunker._split_long_paragraph("TNBC: 200 mg every 3 weeks. (2.2) Ovarian cancer: 400 mg every 6 weeks. (2.2)")
    assert all(not p.startswith("(") for p in pieces)
