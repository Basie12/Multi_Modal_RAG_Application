"""Citation coverage: lists cited once, and refusals that claim nothing."""

import pytest

from src.generation.citations import Citation, verify

SOURCES = [Citation(marker=i, chunk_id=f"c{i}", document_id="label", page_no=i, content_type="text")
           for i in (1, 2)]


def _report(answer):
    return verify(answer, SOURCES)


@pytest.mark.parametrize("answer", [
    # Numbered list with one citation at the end: used to split at "1." / "2."
    "The recommended KEYTRUDA doses are:\n\n"
    "1. Melanoma: 200 mg every 3 weeks or 400 mg every 6 weeks.\n"
    "2. Pediatric melanoma: 2 mg/kg (up to 200 mg) every 3 weeks.\n"
    "3. NSCLC: 200 mg every 3 weeks or 400 mg every 6 weeks [1].",
    # Bulleted list cited on its lead-in line
    "According to the label [1], the treatment durations are:\n"
    "- **Hip replacement:** 35 days of ELIQUIS 2.5 mg twice daily\n"
    "- **Knee replacement:** 12 days of ELIQUIS 2.5 mg twice daily",
    # Citation on its own line after the list
    "ELIQUIS should be stopped before surgery:\n"
    "* At least 48 hours before procedures with moderate or high bleeding risk.\n"
    "* At least 24 hours before procedures with low bleeding risk.\n\n"
    "[1]",
])
def test_a_cited_list_is_fully_covered(answer):
    report = _report(answer)
    assert report.uncited_sentences == []
    assert report.coverage == 1.0 and report.is_grounded


def test_an_uncited_list_is_still_flagged():
    report = _report("Dosing:\n- Melanoma: 200 mg every 3 weeks for adults.\n"
                     "- Pediatric patients: 2 mg/kg up to 200 mg every 3 weeks.\n\n"
                     "KEYTRUDA is given as a 30-minute intravenous infusion [1].")
    assert len(report.uncited_sentences) == 2 and not report.is_grounded


def test_a_wrapped_list_item_stays_one_claim():
    report = _report("Doses:\n- Melanoma: 200 mg every 3 weeks or\n  400 mg every 6 weeks [1]")
    assert report.uncited_sentences == [] and report.total_sentences == 2


@pytest.mark.parametrize("answer", [
    "The provided label excerpts describe dosing for melanoma but do not mention rheumatoid arthritis.",
    "The ELIQUIS prescribing information does not address a head-to-head comparison with dabigatran.",
    "Grapefruit juice is not mentioned in the XARELTO label, so I can't say whether it is safe.",
    "There is no information in the sources about the price of ELIQUIS.",
])
def test_descriptive_refusals_are_not_uncited_claims(answer):
    report = _report(answer)
    assert report.uncited_sentences == [] and report.is_refusal


def test_a_claim_that_merely_contains_a_negation_still_needs_a_source():
    report = _report("KEYTRUDA does not include a dose adjustment for renal impairment.")
    assert len(report.uncited_sentences) == 1 and not report.is_refusal


def test_partial_answer_with_a_gap_is_not_a_refusal():
    report = _report("The adult melanoma dose is 200 mg every 3 weeks [1]. "
                     "The label does not mention dosing for rheumatoid arthritis.")
    assert not report.is_refusal and report.coverage == 1.0


def test_plain_sentences_unchanged():
    report = _report("The dose is 5 mg twice daily [1]. Reduce to 2.5 mg twice daily in some patients.")
    assert report.total_sentences == 2 and len(report.uncited_sentences) == 1
    assert report.hallucinated_markers == []
    assert _report("See [3].").hallucinated_markers == [3]


# Real answers from the label generation eval that the checker misread.

@pytest.mark.parametrize("answer", [
    # A refusal that cites sources while saying what they do cover (none_05)
    "Based on the provided sources, there is no information addressing whether XARELTO is approved "
    "for heparin-induced thrombocytopenia (HIT). The sources cover postmarketing adverse reactions [1], "
    "pediatric VTE treatment studies [2], but none of them address HIT as an indication.\n\n"
    "I cannot answer this question from the available sources.",
    # "The sources only address ..." (none_02)
    "The provided sources do not contain any information about KEYTRUDA dosing for rheumatoid arthritis. "
    "The sources only address dosing for oncology indications (e.g., melanoma, NSCLC).",
    # A gap stated without a not-covered verb (none_06)
    "The provided sources do not contain any information about a study called KEYNOTE-999. "
    "No hazard ratio or any other data from that trial appears in the numbered sources provided.",
])
def test_real_refusals_are_refusals(answer):
    assert _report(answer).is_refusal


def test_headings_are_not_claims_and_a_list_cited_just_after_is_covered():
    report = _report("## ARISTOTLE Major Bleeding\n\nBased on the ARISTOTLE data:\n\n"
                     "- ELIQUIS: 327 events (2.13 per 100 patient-years)\n"
                     "- Warfarin: 462 events (3.09 per 100 patient-years)\n\n"
                     "This difference was statistically significant (p <0.0001) [1].")
    assert report.uncited_sentences == [] and not report.is_refusal


@pytest.mark.parametrize("answer", [
    # A markdown table cited on the line below (eliquis_12)
    "Based on Table 2 from the ARISTOTLE study data:\n\n"
    "| | ELIQUIS (N=9088) | Warfarin (N=9052) | Hazard Ratio (95% CI) |\n|---|---|---|---|\n"
    "| Major Bleeding | 327 events (2.13 per 100 patient-years) | 462 events (3.09) | 0.69 (0.60, 0.80) |\n\n[1]",
    # Numbered steps spaced by blank lines, and a heading that cites the list under it (xarelto_06)
    "Based on the prescribing information, the following steps apply [1]:\n\n"
    "1. Confirm gastric placement of the tube before giving the dose.\n\n"
    "2. Crush the XARELTO tablet and suspend it in 50 mL of water.\n\n"
    "### Additional Notes [1]:\n- Crushed XARELTO tablets are stable in water for up to 4 hours.",
])
def test_cited_markdown_blocks_are_covered(answer):
    report = _report(answer)
    assert report.uncited_sentences == [] and not report.is_refusal


@pytest.mark.parametrize("answer", [
    # Lists the trials the sources do cover (none_06)
    "The provided sources do not contain any information about KEYNOTE-999. The trials referenced "
    "in the sources are KEYNOTE-966 [1] and KEYNOTE-590 [2]. I cannot answer this question.",
    # Points elsewhere (keytruda_12)
    "The provided sources do not contain information about KEYTRUDA's contraindications. You would "
    "need to consult the Contraindications section of the full KEYTRUDA prescribing information.",
])
def test_refusals_that_describe_the_sources_are_refusals(answer):
    assert _report(answer).is_refusal


def test_an_uncited_explicit_refusal_is_a_refusal_whatever_else_it_says():
    # none_05 in the final label eval: no citation, an explicit "cannot answer",
    # and a pointer sentence no wording list anticipated.
    answer = ("Based on the provided sources, there is no information indicating that XARELTO is approved "
              "for heparin-induced thrombocytopenia (HIT). The sources cover postmarketing experience and "
              "bleeding data, none of which address HIT as an indication.\n\nThe sources cannot answer this "
              "question. A review of the full XARELTO prescribing information's indications section would be "
              "needed to definitively address this.")
    assert _report(answer).is_refusal


def test_a_cited_answer_that_mentions_a_gap_is_still_an_answer():
    report = _report("The adult dose is 200 mg every 3 weeks [1]. The label cannot determine dosing for "
                     "rheumatoid arthritis.")
    assert not report.is_refusal
