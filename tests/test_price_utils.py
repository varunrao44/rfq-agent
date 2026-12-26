"""Tests for rfq_agent.price_utils.normalise_price.

Covers: exact unit price, per-100/per-1000 lot sizes, INR→USD and EUR→USD
FX conversion, None input, and all supported lot-size text patterns.

No LLM or network calls are made.

**Validates: Requirements 16.4**
"""

from __future__ import annotations

import pytest

from rfq_agent.price_utils import (
    FX_RATES_TO_USD,
    NormalisedPrice,
    normalise_price,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

INR_RATE = FX_RATES_TO_USD["INR"]   # 0.012
EUR_RATE = FX_RATES_TO_USD["EUR"]   # 1.09


# ---------------------------------------------------------------------------
# 1. Exact unit price (USD, lot_size=1)
# ---------------------------------------------------------------------------

def test_exact_unit_price_usd():
    """A plain USD price with no lot indicator should come back unchanged."""
    result = normalise_price(2.50, "USD", "2.50 each")
    assert isinstance(result, NormalisedPrice)
    assert result.unit_price_usd == pytest.approx(2.50)
    assert result.original_price == 2.50
    assert result.original_currency == "USD"
    assert result.lot_size == 1


# ---------------------------------------------------------------------------
# 2. Per-100 lot size
# ---------------------------------------------------------------------------

def test_per_100_slash():
    """/100 divides the stated price by 100."""
    result = normalise_price(5.00, "USD", "$5.00 /100")
    assert result is not None
    assert result.lot_size == 100
    assert result.unit_price_usd == pytest.approx(5.00 / 100)


def test_per_100_text():
    """'per 100' divides the stated price by 100."""
    result = normalise_price(5.00, "USD", "$5.00 per 100")
    assert result is not None
    assert result.lot_size == 100
    assert result.unit_price_usd == pytest.approx(5.00 / 100)


def test_extracted_per_unit_value_is_not_divided_again():
    """An extracted per-unit value is preserved when raw text states a lot price."""
    result = normalise_price(
        40.2818,
        "USD",
        "Price/Unit: $40281.8 per 1000 units",
    )
    assert result is not None
    assert result.lot_size == 1000
    assert result.unit_price_usd == pytest.approx(40.2818)


def test_extracted_lot_value_is_divided():
    """A raw lot value is divided when it is the extracted price."""
    result = normalise_price(
        40281.8,
        "USD",
        "Price/Unit: $40281.8 per 1000 units",
    )
    assert result is not None
    assert result.lot_size == 1000
    assert result.unit_price_usd == pytest.approx(40.2818)


# ---------------------------------------------------------------------------
# 3. Per-1000 lot size
# ---------------------------------------------------------------------------

def test_per_1000_slash():
    """/1000 divides the stated price by 1000."""
    result = normalise_price(10.00, "USD", "$10.00 /1000")
    assert result is not None
    assert result.lot_size == 1000
    assert result.unit_price_usd == pytest.approx(10.00 / 1000)


def test_per_1000_text():
    """'per 1000' divides the stated price by 1000."""
    result = normalise_price(10.00, "USD", "$10.00 per 1000")
    assert result is not None
    assert result.lot_size == 1000
    assert result.unit_price_usd == pytest.approx(10.00 / 1000)


# ---------------------------------------------------------------------------
# 4. INR → USD conversion
# ---------------------------------------------------------------------------

def test_inr_to_usd():
    """INR price is multiplied by the fixed INR→USD rate."""
    result = normalise_price(100.0, "INR", "₹100 each")
    assert result is not None
    assert result.original_currency == "INR"
    assert result.lot_size == 1
    assert result.unit_price_usd == pytest.approx(100.0 * INR_RATE)


# ---------------------------------------------------------------------------
# 5. EUR → USD conversion
# ---------------------------------------------------------------------------

def test_eur_to_usd():
    """EUR price is multiplied by the fixed EUR→USD rate."""
    result = normalise_price(3.00, "EUR", "€3.00 each")
    assert result is not None
    assert result.original_currency == "EUR"
    assert result.lot_size == 1
    assert result.unit_price_usd == pytest.approx(3.00 * EUR_RATE)


# ---------------------------------------------------------------------------
# 6. None input → returns None
# ---------------------------------------------------------------------------

def test_none_price_returns_none():
    """When unit_price is None the function must return None."""
    assert normalise_price(None, "USD", "price unknown") is None


# ---------------------------------------------------------------------------
# 7. Parametrised lot-size regex patterns
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw_text, expected_lot_size",
    [
        ("$1.00 /100",          100),
        ("$1.00 per 100",       100),
        ("$1.00 /1000",         1000),
        ("$1.00 per 1000",      1000),
        ("$1.00 per thousand",  1000),
        ("$1.00 per 1k",        1000),
        ("$1.00 each",          1),    # no lot indicator → lot_size 1
    ],
)
def test_lot_size_patterns(raw_text: str, expected_lot_size: int):
    """Every supported lot-size pattern produces the correct lot_size."""
    result = normalise_price(1.00, "USD", raw_text)
    assert result is not None
    assert result.lot_size == expected_lot_size
    assert result.unit_price_usd == pytest.approx(1.00 / expected_lot_size)
