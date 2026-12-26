"""Tests for reviewer-facing proposal presentation helpers."""

from ui.components.proposal_view import _flag_counts, _flag_rows, _flag_type_text


def test_flag_type_text_is_readable() -> None:
    assert _flag_type_text("LEAD_TIME_TOO_LONG") == "Lead time too long"
    assert _flag_type_text("MOQ_ABOVE_NEED") == "MOQ above need"


def test_flag_rows_include_severity_part_and_details() -> None:
    rows = _flag_rows(
        [
            {
                "type": "MISSING_LINE",
                "bom_part_number": "IC-NE555",
                "message": "No matching quote line.",
            }
        ]
    )

    assert rows == [
        {
            "Severity": "High",
            "Issue": "Missing line",
            "BOM Part #": "IC-NE555",
            "Details": "No matching quote line.",
        }
    ]


def test_flag_counts_summarize_issue_types() -> None:
    counts = _flag_counts(
        [
            {"type": "LEAD_TIME_TOO_LONG"},
            {"type": "LEAD_TIME_TOO_LONG"},
            {"type": "MISSING_LINE"},
        ]
    )

    assert counts == [
        {"Issue": "Lead time too long", "Count": 2},
        {"Issue": "Missing line", "Count": 1},
    ]
