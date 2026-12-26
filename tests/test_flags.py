"""Unit tests for the flag_issues node. No LLM calls required."""

import datetime
from typing import Optional

from rfq_agent.models import BomLine, Flag, FlagType, Match, QuoteLine
from rfq_agent.nodes.flag_issues import flag_issues


def _make_bom(
    part_number: str = "PART-001",
    quantity_needed: int = 10,
    need_by_date: Optional[datetime.date] = None,
) -> BomLine:
    return BomLine(
        part_number=part_number,
        description="Test part",
        quantity_needed=quantity_needed,
        need_by_date=need_by_date or (datetime.date.today() + datetime.timedelta(days=30)),
    )


def _make_quote(
    part_number: str = "PART-001",
    unit_price: Optional[float] = 1.0,
    moq: Optional[int] = None,
    lead_time_days: Optional[int] = None,
    is_substitute: bool = False,
    quantity_offered: int = 10,
) -> QuoteLine:
    return QuoteLine(
        raw_text="test quote line",
        part_number=part_number,
        unit_price=unit_price,
        moq=moq,
        lead_time_days=lead_time_days,
        is_substitute=is_substitute,
        quantity_offered=quantity_offered,
    )


def _make_match(quote_line: QuoteLine, bom_line: Optional[BomLine] = None, confidence: float = 1.0) -> Match:
    return Match(
        quote_line=quote_line,
        bom_line=bom_line,
        confidence=confidence,
        reason="test match",
    )


def _flag_types(flags: list[Flag]) -> list[FlagType]:
    return [f.type for f in flags]


def test_moq_above_need() -> None:
    """MOQ_ABOVE_NEED flag is raised when supplier MOQ exceeds required quantity."""
    bom_line = _make_bom(quantity_needed=25)
    quote_line = _make_quote(moq=50, unit_price=1.0, is_substitute=False)
    match = _make_match(quote_line, bom_line, confidence=1.0)

    state = {"matches": [match], "bom_lines": [bom_line]}
    result = flag_issues(state)

    assert FlagType.MOQ_ABOVE_NEED in _flag_types(result["flags"])


def test_lead_time_too_long() -> None:
    """LEAD_TIME_TOO_LONG flag is raised when delivery would arrive after the need-by date."""
    need_by_date = datetime.date.today() + datetime.timedelta(days=1)
    bom_line = _make_bom(need_by_date=need_by_date)
    quote_line = _make_quote(lead_time_days=365)
    match = _make_match(quote_line, bom_line)

    state = {"matches": [match], "bom_lines": [bom_line]}
    result = flag_issues(state)

    assert FlagType.LEAD_TIME_TOO_LONG in _flag_types(result["flags"])


def test_missing_line_no_bom_match() -> None:
    """MISSING_LINE flag is raised when a quote line has no corresponding BOM line."""
    quote_line = _make_quote()
    match = _make_match(quote_line, bom_line=None)

    state = {"matches": [match], "bom_lines": []}
    result = flag_issues(state)

    assert FlagType.MISSING_LINE in _flag_types(result["flags"])


def test_missing_line_bom_not_in_quote() -> None:
    """MISSING_LINE flag is raised for a BOM part that has no line in the quote."""
    matched_bom = _make_bom(part_number="PART-001")
    unmatched_bom = _make_bom(part_number="PART-002")
    quote_line = _make_quote(part_number="PART-001")
    match = _make_match(quote_line, matched_bom)

    state = {"matches": [match], "bom_lines": [matched_bom, unmatched_bom]}
    result = flag_issues(state)

    missing_flags = [f for f in result["flags"] if f.type == FlagType.MISSING_LINE]
    assert any(f.bom_part_number == "PART-002" for f in missing_flags)


def test_substitute_part() -> None:
    """SUBSTITUTE_PART flag is raised when the supplier offers a substitute part."""
    bom_line = _make_bom()
    quote_line = _make_quote(is_substitute=True)
    match = _make_match(quote_line, bom_line)

    state = {"matches": [match], "bom_lines": [bom_line]}
    result = flag_issues(state)

    assert FlagType.SUBSTITUTE_PART in _flag_types(result["flags"])


def test_price_unclear() -> None:
    """PRICE_UNCLEAR flag is raised when unit price could not be extracted."""
    bom_line = _make_bom()
    quote_line = _make_quote(unit_price=None)
    match = _make_match(quote_line, bom_line)

    state = {"matches": [match], "bom_lines": [bom_line]}
    result = flag_issues(state)

    assert FlagType.PRICE_UNCLEAR in _flag_types(result["flags"])
