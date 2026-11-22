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
