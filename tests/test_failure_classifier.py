"""Tests for all eight failure classifier labels.

One test per label, using hand-crafted dicts — no LLM or network.

**Validates: Requirements 17.3**
"""

from __future__ import annotations

from rfq_agent.failure_classifier import classify_failures


# ---------------------------------------------------------------------------
# Minimal spec helpers for labels that require a CaseSpec
# ---------------------------------------------------------------------------

class _BomLineSpec:
    def __init__(self, part_number: str) -> None:
        self.part_number = part_number


class _SupplierLineSpec:
    def __init__(
        self,
        part_number: str,
        unit_price: float,
        currency: str = "USD",
        price_lot_size: int = 1,
    ) -> None:
        self.bom_line = _BomLineSpec(part_number)
        self.unit_price = unit_price
        self.currency = currency
        self.price_lot_size = price_lot_size


class _CaseSpec:
    def __init__(self, supplier_lines: list) -> None:
        self.supplier_lines = supplier_lines


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_wrong_match() -> None:
    """Predicted match maps the same quote part to the wrong BOM part number."""
    # Expected: quote part Q-001 → BOM part BOM-A
    expected_dict = {
        "matches": [
            {"quote_part_number": "Q-001", "bom_part_number": "BOM-A", "unit_price_usd": 1.0}
        ],
        "flags": [],
    }
    # Predicted: quote part Q-001 → BOM part BOM-B (wrong)
    predicted_matches = [
        {"bom_part_number": "BOM-B", "quote_part_number": "Q-001", "unit_price": 1.0, "currency": "USD", "raw_text": ""}
    ]

    labels = classify_failures(predicted_matches, [], expected_dict)

    assert "wrong_match" in labels


def test_missed_line() -> None:
    """An expected BOM part has no corresponding predicted match."""
    expected_dict = {
        "matches": [
            {"quote_part_number": "Q-001", "bom_part_number": "BOM-A"}
        ],
        "flags": [],
    }
    # Predicted matches are empty — no match for BOM-A
    labels = classify_failures([], [], expected_dict)

    assert "missed_line" in labels


def test_hallucinated_line() -> None:
    """Predicted match references a BOM part that does not appear in expected."""
    expected_dict = {
        "matches": [
            {"quote_part_number": "Q-001", "bom_part_number": "BOM-A"}
        ],
        "flags": [],
    }
    # Predicted references BOM-GHOST which is not in expected
    predicted_matches = [
        {"bom_part_number": "BOM-GHOST", "quote_part_number": "Q-999", "unit_price": 1.0, "currency": "USD", "raw_text": ""}
    ]

    labels = classify_failures(predicted_matches, [], expected_dict)

    assert "hallucinated_line" in labels


def test_wrong_price() -> None:
    """Normalised predicted price differs from expected by more than 1%; no spec provided."""
    expected_dict = {
        "matches": [
            {"quote_part_number": "Q-001", "bom_part_number": "BOM-A", "unit_price_usd": 1.00}
        ],
        "flags": [],
    }
    # Predicted price is 2.00 USD — 100% off
    predicted_matches = [
        {"bom_part_number": "BOM-A", "quote_part_number": "Q-001", "unit_price": 2.00, "currency": "USD", "raw_text": ""}
    ]

    labels = classify_failures(predicted_matches, [], expected_dict)

    assert "wrong_price" in labels


def test_pydantic_flag_enum_matches_expected_dict() -> None:
    """Pydantic flag enums must compare to expected lower-case type strings."""
    from rfq_agent.models import Flag, FlagType

    predicted = [
        Flag(
            type=FlagType.LEAD_TIME_TOO_LONG,
            bom_part_number="BOM-A",
            message="Late",
        )
    ]
    expected = {
        "matches": [],
        "flags": [{"type": "lead_time_too_long", "part_number": "BOM-A"}],
    }

    assert classify_failures([], predicted, expected) == []


def test_expected_aliases_match_agent_flag_types() -> None:
    """Generator flag names must compare to canonical agent flag types."""
    from rfq_agent.models import Flag, FlagType

    predicted = [
        Flag(
            type=FlagType.SUBSTITUTE_PART,
            bom_part_number="BOM-A",
            message="Alternative",
        ),
        Flag(
            type=FlagType.MOQ_ABOVE_NEED,
            bom_part_number="BOM-B",
            message="MOQ too high",
        ),
    ]
    expected = {
        "matches": [],
        "flags": [
            {"type": "substitute", "part_number": "BOM-A"},
            {"type": "moq_too_high", "part_number": "BOM-B"},
        ],
    }

    assert classify_failures([], predicted, expected) == []


def test_unit_error() -> None:
    """Agent returned the per-lot raw price instead of the per-unit price (lot norm missing).

    Spec: unit_price=100.0, price_lot_size=100, currency=USD.
    Correct per-unit USD = 100.0 / 100 = 1.00.
    Agent predicted unit_price=100.0 (the full per-lot amount) — a unit_error.
    """
    spec_line = _SupplierLineSpec("BOM-A", unit_price=100.0, currency="USD", price_lot_size=100)
    spec = _CaseSpec(supplier_lines=[spec_line])

    expected_dict = {
        "matches": [
            # Correct normalised price would be 1.00 USD per unit
            {"quote_part_number": "Q-001", "bom_part_number": "BOM-A", "unit_price_usd": 1.00}
        ],
        "flags": [],
    }
    # Agent reports the per-lot raw price as if it were per-unit
    predicted_matches = [
        {"bom_part_number": "BOM-A", "quote_part_number": "Q-001", "unit_price": 100.0, "currency": "USD", "raw_text": ""}
    ]

    labels = classify_failures(predicted_matches, [], expected_dict, spec=spec)

    assert "unit_error" in labels


def test_currency_error() -> None:
    """Agent returned the numeric value in original currency without applying FX conversion.

    Spec: unit_price=10.0 EUR, price_lot_size=1.
    Correct per-unit USD = 10.0 * 1.09 = 10.90.
    Agent predicted unit_price=10.0 with currency="USD" — numeric is right but treated as USD.
    _refine_price_label checks: pred_raw (10.0) ≈ per_unit_orig (10.0 / 1 = 10.0) → currency_error.
    """
    spec_line = _SupplierLineSpec("BOM-B", unit_price=10.0, currency="EUR", price_lot_size=1)
    spec = _CaseSpec(supplier_lines=[spec_line])

    expected_dict = {
        "matches": [
            # Correct normalised price: 10.0 * 1.09 = 10.90 USD
            {"quote_part_number": "Q-002", "bom_part_number": "BOM-B", "unit_price_usd": 10.90}
        ],
        "flags": [],
    }
    # Agent reports 10.0 as USD — correct number but forgot the FX conversion
    predicted_matches = [
        {"bom_part_number": "BOM-B", "quote_part_number": "Q-002", "unit_price": 10.0, "currency": "USD", "raw_text": ""}
    ]

    labels = classify_failures(predicted_matches, [], expected_dict, spec=spec)

    assert "currency_error" in labels


def test_missed_flag() -> None:
    """An expected flag is absent from the predicted flags."""
    expected_dict = {
        "matches": [],
        "flags": [
            {"type": "MOQ_ABOVE_NEED", "bom_part_number": "BOM-A"}
        ],
    }
    # Predicted flags are empty — the MOQ flag was missed
    labels = classify_failures([], [], expected_dict)

    assert "missed_flag" in labels


def test_false_flag() -> None:
    """Predicted flags contain a flag that does not appear in expected."""
    expected_dict = {
        "matches": [],
        "flags": [],
    }
    # Predicted has a flag that shouldn't be there
    predicted_flags = [
        {"type": "SUBSTITUTE_PART", "bom_part_number": "BOM-A"}
    ]

    labels = classify_failures([], predicted_flags, expected_dict)

    assert "false_flag" in labels
