"""Header promotion in TableExtractor."""

from src.parsing.tables import TableExtractor


def test_short_labels_are_promoted():
    usable, warning = TableExtractor._header_is_usable(["Milestone", "Amount", "Date"])
    assert usable and warning is None


def test_headerless_milestone_table_is_not_promoted():
    # First row of the CCSC2 schedule: data, not column names.
    row = [
        "Milestone #1: Starship Orbital Flight Attempt\n"
        "Starship with Super Heavy booster attempts first flight from Starbase,\nTexas",
        "Q3 2023",
    ]
    usable, warning = TableExtractor._header_is_usable(row)
    assert not usable and "looks like data" in warning


def test_long_single_line_cell_is_not_a_header():
    usable, _ = TableExtractor._header_is_usable(["x" * 61, "Q1 2024"])
    assert not usable


def test_headerless_table_keeps_every_row():
    grid = [["Milestone #1: Kickoff\nreview", "Q3 2023"], ["Milestone #2: PDR\nreview", "Q4 2023"]]
    record = TableExtractor("unused.pdf")._build_record(grid, page_number=3, table_index=1)
    assert not record.header_promoted
    assert record.row_count == 2
    assert "Milestone #1" in record.markdown


# ---------------------------------------------------------------------------
# FDA label tables: two-row headers, stub columns, page breaks, captions
# ---------------------------------------------------------------------------

from src.core.models import ContentType, PageRecord  # noqa: E402
from src.parsing.chunker import Chunker  # noqa: E402
from src.parsing.tables import _Segment  # noqa: E402

EXTRACTOR = TableExtractor("unused.pdf")

# Keytruda Table 10 (p. 37), as pdfplumber returns it.
TWO_ROW = [
    ["Adverse\nReaction", "KEYTRUDA\n200 mg every 3 weeks\nn=405", "", "Placebo\nn=202", ""],
    ["", "All Grades*\n(%)", "Grades 3-4\n(%)", "All Grades\n(%)", "Grades 3-4\n(%)"],
    ["Nausea", "56", "3.5", "52", "3.5"],
    ["Fatigue", "41", "5", "38", "2.5"],
]


def test_spanning_header_is_combined_with_sub_header():
    record = EXTRACTOR._build_record(TWO_ROW, page_number=37, table_index=1)
    assert record.header_rows == 2
    assert record.headers == [
        "Adverse Reaction",
        "KEYTRUDA 200 mg every 3 weeks n=405 — All Grades* (%)",
        "KEYTRUDA 200 mg every 3 weeks n=405 — Grades 3-4 (%)",
        "Placebo n=202 — All Grades (%)",
        "Placebo n=202 — Grades 3-4 (%)",
    ]
    assert record.row_count == 2 and record.body[0][0] == "Nausea"


def test_numeric_second_row_is_data_not_a_sub_header():
    grid = [["Arm", "Week", ""], ["", "12", "24"], ["A", "1", "2"]]
    assert TableExtractor._two_row_header(grid) is None


def test_blank_corner_cell_names_the_row_label_column():
    # Eliquis Table 2: the corner above the row labels is empty.
    grid = [
        ["", "ELIQUIS\nN=9088\nn (per 100 pt-\nyear)", "Warfarin\nN=9052", "Hazard Ratio\n(95% CI)", "P-value"],
        ["Major", "327 (2.13)", "462 (3.09)", "0.69 (0.60, 0.80)", "<0.0001"],
    ]
    record = EXTRACTOR._build_record(grid, page_number=12, table_index=1)
    assert record.header_rows == 1
    assert record.headers[0] == "Row"
    assert record.headers[1] == "ELIQUIS N=9088 n (per 100 pt- year)"
    assert record.row_count == 1


def test_blank_spacer_rows_do_not_hide_the_header():
    grid = [TWO_ROW[0], ["", "", "", "", ""], *TWO_ROW[1:]]
    record = EXTRACTOR._build_record(grid, page_number=37, table_index=1)
    assert record.header_rows == 2 and record.row_count == 2


def test_wrapped_labels_are_a_header_but_long_lines_are_not():
    usable, _ = TableExtractor._header_is_usable(["Parameter", "XARELTO\nN=7111\nn (%/year)", "Warfarin\nN=7125"])
    assert usable
    usable, _ = TableExtractor._header_is_usable(["Parameter", "0.69 (0.60, 0.80)"])
    assert not usable


def test_boxes_and_empty_layout_grids_are_not_tables():
    assert TableExtractor._is_layout([["HIGHLIGHTS OF PRESCRIBING INFORMATION ..."], ["..."]])
    assert TableExtractor._is_layout([["", "", ""], ["Step 1", "", ""], ["", "", ""], ["", "", ""]])
    assert not TableExtractor._is_layout(TWO_ROW)


def _seg(page, grid, top, bottom, caption=None):
    return _Segment(page, grid, top, bottom, first_on_page=True, last_on_page=True,
                    row_pages=[page] * len(grid), caption=caption)


def test_table_running_over_a_page_break_is_joined_with_row_pages():
    # Eliquis Table 5: starts at the foot of p. 16, header repeated on p. 17.
    first = _seg(16, TWO_ROW, 0.68, 0.95, caption="Table 5: Adverse Reactions")
    rest = _seg(17, TWO_ROW[:2] + [["Anemia", "3", "1", "2", "0"]], 0.06, 0.30)
    [table] = EXTRACTOR._join_continued([first, rest])
    assert [r[0] for r in table.grid[2:]] == ["Nausea", "Fatigue", "Anemia"]   # repeated header dropped
    record = EXTRACTOR._build_record(table.grid, 16, 1, row_pages=table.row_pages, caption=table.caption)
    assert record.pages == [16, 17]
    assert record.row_pages == [16, 16, 17]
    assert record.table_label == "Table 5"


def test_a_new_captioned_table_at_the_top_of_a_page_is_not_joined():
    # Keytruda Table 9 (p. 36) has the same width as Table 8 ending p. 35.
    first = _seg(35, TWO_ROW, 0.40, 0.89, caption="Table 8: Adverse Reactions")
    second = _seg(36, TWO_ROW, 0.10, 0.32, caption="Table 9: Laboratory Abnormalities")
    assert len(EXTRACTOR._join_continued([first, second])) == 2


def test_continuation_split_into_other_columns_keeps_the_caption():
    first = _seg(13, [["Indication", "Dosage", "Duration"], ["Monotherapy", "200 mg", "24 months"]],
                 0.50, 0.97, caption="Table 1: Recommended Dosage")
    rest = _seg(14, [["", "NSCLC", "200 mg", "Until progression", ""]] * 2, 0.05, 0.90)
    joined = EXTRACTOR._join_continued([first, rest])
    assert len(joined) == 2
    assert joined[1].continued and joined[1].caption == "Table 1: Recommended Dosage"


def test_row_groups_cite_the_page_of_their_rows_and_fit_the_token_budget():
    rows = [[f"Reaction {i}", "word " * 30, "1", "2", "3"] for i in range(24)]
    grid = TWO_ROW[:2] + rows
    pages = [16, 16] + [16] * 12 + [17] * 12
    record = EXTRACTOR._build_record(grid, 16, 1, row_pages=pages, caption="Table 5: Adverse Reactions")
    chunker = Chunker(doc_title="eliquis", chunk_size_tokens=200)
    chunker.chunk_pages([PageRecord(page_number=16, text="5.1 Bleeding\nTable 5: Adverse Reactions\n" + "x " * 40)])
    chunks = chunker.chunk_tables([record])

    summary, groups = chunks[0], chunks[1:]
    assert summary.content_type == ContentType.TABLE_SUMMARY
    assert "Table 5: Adverse Reactions" in summary.text and "pages 16-17" in summary.text
    assert all(c.content_type == ContentType.TABLE_ROWS for c in groups)
    assert {c.page_number for c in groups} == {16, 17}
    for c in groups:                                   # a group never straddles the page break
        first, last = c.metadata["row_start"] - 1, c.metadata["row_end"] - 1
        assert record.page_of_row(first) == record.page_of_row(last) == c.page_number
        assert c.token_estimate <= 200 + 40            # budget plus the contextual prefix
    covered = [n for c in groups for n in range(c.metadata["row_start"], c.metadata["row_end"] + 1)]
    assert covered == list(range(1, 25))


def test_wrapped_caption_keeps_its_last_line():
    # Eliquis Table 3: the trial name wraps onto a separate, centred text block.
    import pymupdf as fitz
    from src.parsing.tables import _caption_text, _page_lines

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 380), "Table 3: Bleeding Events in Patients with Nonvalvular Atrial Fibrillation in")
    page.insert_text((265, 394), "AVERROES")
    page.insert_text((60, 470), "Text after the table.")
    lines = _page_lines(page)
    start = next(r for r, t in lines if t.startswith("Table 3"))
    assert _caption_text(lines, start, until=400).endswith("Fibrillation in AVERROES")
