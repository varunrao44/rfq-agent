"""Offline integrity tests for the hand-labelled gold evaluation set."""

from __future__ import annotations

import json
from pathlib import Path


GOLD_DIR = Path("data/cases")
VALID_FLAG_TYPES = {
    "MOQ_ABOVE_NEED",
    "LEAD_TIME_TOO_LONG",
    "MISSING_LINE",
    "SUBSTITUTE_PART",
    "PRICE_UNCLEAR",
}


def test_gold_set_contains_twenty_cases():
    cases = sorted(
        path for path in GOLD_DIR.iterdir()
        if path.is_dir()
        and (path / "quote.txt").exists()
        and (path / "expected.json").exists()
    )
    assert len(cases) == 20


def test_every_gold_case_has_valid_ground_truth():
    for case_dir in sorted(GOLD_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        quote_path = case_dir / "quote.txt"
        expected_path = case_dir / "expected.json"
        if not quote_path.exists() or not expected_path.exists():
            continue

        assert quote_path.read_text(encoding="utf-8").strip()
        expected = json.loads(expected_path.read_text(encoding="utf-8"))

        matches = expected.get("matches")
        flags = expected.get("flags")
        assert isinstance(matches, list)
        assert isinstance(flags, list)

        for match in matches:
            assert match.get("quote_part_number") or match.get("quoted_part_number")
            assert match.get("bom_part_number")

        for flag in flags:
            assert flag.get("type") in VALID_FLAG_TYPES
            assert flag.get("bom_part_number")


def test_gold_set_covers_all_procurement_flag_types():
    covered: set[str] = set()
    for expected_path in GOLD_DIR.glob("*/expected.json"):
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        covered.update(flag["type"] for flag in expected.get("flags", []))

    assert covered == VALID_FLAG_TYPES
