"""Focused tests for deterministic quote extraction safeguards."""

import datetime

from rfq_agent.nodes.extract_quote import _has_substitute_suffix
from rfq_agent.nodes.match_to_bom import match_to_bom
from rfq_agent.models import BomLine, QuoteLine


def test_known_substitute_suffixes() -> None:
    assert _has_substitute_suffix("LM393N-B")
    assert _has_substitute_suffix("SN74LS00N-ALT")
    assert not _has_substitute_suffix("MMBT3904LT1G-TR")
    assert not _has_substitute_suffix("EEUFR1E471-ND")


def test_exact_match_clears_hallucinated_substitute_flag() -> None:
    bom = BomLine(
        part_number="DMNS4008-7",
        description="MOSFET",
        quantity_needed=100,
        need_by_date=datetime.date(2027, 1, 1),
    )
    quote = QuoteLine(
        raw_text="DMNS4008-7",
        part_number="DMNS4008-7",
        unit_price=1.0,
        quantity_offered=100,
        is_substitute=True,
    )

    state = match_to_bom(
        {
            "bom_lines": [bom],
            "quote_lines": [quote],
        }
    )

    assert state["matches"][0].quote_line.is_substitute is False
