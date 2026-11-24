"""Section headings from a label's own contents list, and section carry-forward.

Synthetic pages shaped like FDA prescribing information: Highlights and the
contents list up front, then the full prescribing information. The false
headings are real lines from the Keytruda and Eliquis labels.
"""

import pytest

from src.core.models import PageRecord
from src.parsing.chunker import Chunker
from src.parsing.outline import SectionOutline

FRONT = """HIGHLIGHTS OF PRESCRIBING INFORMATION
The recommended dose is 5 mg twice daily. (2.1)
FULL PRESCRIBING INFORMATION: CONTENTS*
WARNING: BLEEDING RISK
1 INDICATIONS AND USAGE
1.1 Reduction of Risk of Stroke and Systemic Embolism in Nonvalvular Atrial
2 DOSAGE AND ADMINISTRATION
2.5 Converting from or to DRUGX
5 WARNINGS AND PRECAUTIONS
5.1 Severe and Fatal Immune-Mediated Adverse Reactions
14 CLINICAL STUDIES
14.1 Melanoma"""

BODY_1 = """Fibrillation
FULL PRESCRIBING INFORMATION
WARNING: BLEEDING RISK
DRUGX increases the risk of bleeding.
1 INDICATIONS AND USAGE
1.1 Reduction of Risk of Stroke and Systemic Embolism in Nonvalvular
Atrial Fibrillation
DRUGX is indicated to reduce the risk of stroke."""

BODY_2 = """2 DOSAGE AND ADMINISTRATION
2.5 Converting from or to DRUGX
Switching from warfarin to DRUGX: discontinue warfarin first.
2.5 mg, yellow, round, biconvex, film-coated tablets.
5 WARNINGS AND PRECAUTIONS
5.1 Severe and Fatal Immune-Mediated Adverse Reactions
Immune-mediated reactions can be severe."""

BODY_3 = """continues the warnings from the previous page.
14 CLINICAL STUDIES
14.1 Melanoma
Hazard ratio
0.69 (0.52, 0.90)
Median PFS
5.1 (4.9, 6.0)
MEDICATION GUIDE
Read this before you start taking DRUGX."""


def _pages(*texts):
    return [PageRecord(page_number=i + 1, text=t, char_count=len(t), has_selectable_text=True)
            for i, t in enumerate(texts)]


LABEL = _pages(FRONT, BODY_1, BODY_2, BODY_3)


@pytest.fixture
def outline():
    return SectionOutline.from_pages(LABEL)


# ------------------------------------------------------------
# Outline
# ------------------------------------------------------------


def test_outline_reads_contents_and_body_start(outline):
    assert outline.body_start_page == 2
    assert set(outline.titles) == {"1", "1.1", "2", "2.5", "5", "5.1", "14", "14.1"}


def test_highlights_text_does_not_enter_the_outline(outline):
    # "5 mg twice daily" is lower-case after the number: not a contents entry.
    assert outline.titles["5"] == "warnings and precautions"


@pytest.mark.parametrize("line, section", [
    ("5.1 Severe and Fatal Immune-Mediated Adverse Reactions", "5.1"),
    ("1.1 Reduction of Risk of Stroke and Systemic Embolism in Nonvalvular", "1.1"),  # wraps differently
    ("2.5 Converting from or to DRUGX", "2.5"),
    ("14 CLINICAL STUDIES", "14"),
    ("WARNING: BLEEDING RISK", "Boxed Warning"),
    ("MEDICATION GUIDE", "Medication Guide"),
])
def test_listed_headings_are_recognised(outline, line, section):
    assert outline.heading(line) == section


@pytest.mark.parametrize("line", [
    "0.69 (0.52, 0.90)",                                   # hazard ratio (Keytruda p117)
    "5.1 (4.9, 6.0)",                                      # median with CI (Keytruda p149)
    "2.5 mg, yellow, round, biconvex, film-coated tablets.",  # tablet description (Eliquis p9)
    "5 mg twice daily",
    "3 Something not in the contents",
])
def test_section_shaped_data_is_not_a_heading(outline, line):
    assert outline.heading(line) is None


def test_documents_without_contents_get_no_outline():
    assert SectionOutline.from_pages(_pages("ARTICLE 1. AUTHORITY\nText.", "2. PURPOSE\nMore.")) is None


# ------------------------------------------------------------
# Chunker with an outline
# ------------------------------------------------------------


@pytest.fixture
def chunks():
    return Chunker(doc_title="drugx").chunk_pages(LABEL)


def _section_of(chunks, needle):
    return next(c.section_ref for c in chunks if needle in c.text)


def test_highlights_are_labelled_and_the_contents_list_is_not_chunked(chunks):
    front = [c for c in chunks if c.page_number == 1]
    assert len(front) == 1 and front[0].section_ref == "Highlights"
    assert "5 mg twice daily" in front[0].text
    assert not any("FULL PRESCRIBING INFORMATION: CONTENTS" in c.text for c in chunks)
    assert not any("14.1 Melanoma" in c.text and c.page_number == 1 for c in chunks)


def test_contents_tail_on_body_page_is_not_chunked(chunks):
    # "Fibrillation" is the wrapped end of a contents entry, above the
    # "FULL PRESCRIBING INFORMATION" line on the body's first page.
    assert not any(c.text.split("\n\n", 1)[1].strip() == "Fibrillation" for c in chunks)


@pytest.mark.parametrize("needle, section", [
    ("increases the risk of bleeding", "Boxed Warning"),
    ("indicated to reduce the risk of stroke", "1.1"),
    ("discontinue warfarin first", "2.5"),
    ("2.5 mg, yellow, round", "2.5"),                       # was "§ 2.5" as its own fake heading
    ("can be severe", "5.1"),
    ("continues the warnings", "5.1"),                      # carried across the page break
    ("0.69 (0.52, 0.90)", "14.1"),                          # was "§ 0.69"
    ("5.1 (4.9, 6.0)", "14.1"),                             # was "§ 5.1"
    ("before you start taking", "Medication Guide"),        # does not inherit § 14.1
])
def test_every_chunk_gets_the_section_it_belongs_to(chunks, needle, section):
    assert _section_of(chunks, needle) == section


def test_prefix_reads_section_sign_only_for_numbered_sections(chunks):
    texts = {c.section_ref: c.text.split("\n\n", 1)[0] for c in chunks}
    assert texts["14.1"].endswith("§ 14.1")
    assert texts["Medication Guide"].endswith("— Medication Guide")


# ------------------------------------------------------------
# Contracts: no outline, numeric pattern, but sections now carry forward
# ------------------------------------------------------------


def test_contract_sections_carry_across_pages():
    pages = _pages("ARTICLE 7. LIABILITY\nThe parties waive claims.",
                   "continued liability text on the next page.",
                   "ARTICLE 8. TERM\nFive years.")
    chunks = Chunker(doc_title="contract").chunk_pages(pages)
    assert [c.section_ref for c in chunks] == ["7", "7", "8"]


def test_new_section_does_not_start_with_previous_sections_overlap():
    long_para = "Sentence of the previous clause. " * 40           # ~330 tokens
    text = f"ARTICLE 1. FIRST\n\n{long_para}\n\n{long_para}\n\nARTICLE 2. SECOND\n\nShort."
    chunks = Chunker(doc_title="c", chunk_size_tokens=400).chunk_pages(_pages(text))
    second = next(c for c in chunks if c.section_ref == "2")
    assert second.text.split("\n\n", 1)[1].startswith("ARTICLE 2. SECOND")
