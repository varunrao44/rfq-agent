"""Price normalisation utilities for rfq-agent.

Converts extracted quote prices to a canonical per-unit USD amount,
handling lot-size pricing and multi-currency inputs.
"""

from __future__ import annotations

import re
from math import isclose
from typing import Optional

from pydantic import BaseModel

# Fixed reference exchange rates to USD.
# Source: ECB reference rates, 2026-12-11.
# These are intentionally static; live rates are not used.
FX_RATES_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.09,
    "INR": 0.012,
}

# Regex patterns that signal the stated price is for a lot rather than a single unit.
# Each pattern captures an optional numeric quantity; named text forms map to fixed sizes.
# Note: text forms (thousand, 1k) are listed before the generic numeric group so they
# take priority over patterns that would otherwise grab only the leading digit.
_LOT_PATTERN = re.compile(
    r"""
    (?:
        /\s*(?P<slash_qty>\d[\d,]*)       # /100  or /1000
      | per\s+thousand                    # per thousand  → 1000
      | per\s+1k                          # per 1k        → 1000
      | per\s+(?P<per_qty>\d[\d,]*)       # per 100  or per 1000
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_CURRENCY_AMOUNT_PATTERN = re.compile(
    r"""
    (?:
        [$€₹]
      | \b(?:USD|EUR|INR)\b
    )
    \s*
    (?P<amount>-?\d[\d,]*(?:\.\d+)?)
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _detect_lot_size(raw_text: str) -> int:
    """Return the lot size implied by *raw_text*, or 1 if none is detected."""
    match = _LOT_PATTERN.search(raw_text)
    if match is None:
        return 1

    # Named text forms with no captured digit group.
    full = match.group(0).lower().strip()
    if "thousand" in full or "1k" in full:
        return 1000

    # Numeric forms — /100, per 100, /1000, per 1000, etc.
    raw_qty = match.group("slash_qty") or match.group("per_qty")
    if raw_qty:
        qty = int(raw_qty.replace(",", ""))
        return qty if qty > 0 else 1

    return 1  # fallback, should not be reached


def _is_extracted_per_unit(
    unit_price: float,
    lot_size: int,
    raw_text: str,
) -> bool:
    """Return whether the extracted value is already a per-unit price.

    Structured extraction can return the per-unit value even when the raw
    quote explicitly states a lot price. In that case, ``unit_price * lot_size``
    matches the currency amount in the raw text.
    """
    if lot_size <= 1:
        return False

    amounts = [
        float(match.group("amount").replace(",", ""))
        for match in _CURRENCY_AMOUNT_PATTERN.finditer(raw_text)
    ]
    per_unit_candidate = unit_price * lot_size

    return any(
        isclose(per_unit_candidate, amount, rel_tol=1e-6, abs_tol=1e-9)
        for amount in amounts
    )


class NormalisedPrice(BaseModel):
    """A price expressed in canonical per-unit USD terms."""

    unit_price_usd: float
    """Price for a single unit, converted to USD."""

    original_price: float
    """The price as stated in the quote (before lot division and FX conversion)."""

    original_currency: str
    """ISO 4217 currency code from the quote."""

    lot_size: int
    """The lot size detected in *raw_text*; 1 means the quote was already per-unit."""


def normalise_price(
    unit_price: Optional[float],
    currency: str,
    raw_text: str,
) -> Optional[NormalisedPrice]:
    """Normalise *unit_price* to a per-unit USD amount.

    Args:
        unit_price: Price as extracted from the quote line, or None if unclear.
        currency: ISO 4217 currency code (e.g. ``"USD"``, ``"EUR"``, ``"INR"``).
        raw_text: The verbatim quote line; used to detect lot-size pricing.

    Returns:
        A :class:`NormalisedPrice` on success, or ``None`` when *unit_price* is None.

    The function:
    1. Returns ``None`` immediately if *unit_price* is ``None``.
    2. Detects lot-size pricing from *raw_text* (e.g. "/100", "per thousand")
       and divides the stated price by the lot size.
    3. Converts the per-unit price to USD using :data:`FX_RATES_TO_USD`.
       Currencies not in the table are treated as USD (rate = 1.0).
    """
    if unit_price is None:
        return None

    lot_size = _detect_lot_size(raw_text)
    if lot_size <= 0:
        lot_size = 1

    price_per_unit_original = (
        unit_price
        if _is_extracted_per_unit(unit_price, lot_size, raw_text)
        else unit_price / lot_size
    )

    fx_rate = FX_RATES_TO_USD.get(currency.upper(), 1.0)
    price_per_unit_usd = price_per_unit_original * fx_rate

    return NormalisedPrice(
        unit_price_usd=price_per_unit_usd,
        original_price=unit_price,
        original_currency=currency.upper(),
        lot_size=lot_size,
    )
