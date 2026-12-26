"""
data_gen/behaviours.py

Defines the SupplierBehaviour enum and one apply_behaviour() function that
maps a BOM line + behaviour to a SupplierLineSpec deterministically using
a caller-supplied random.Random instance.

This module deliberately has no imports from spec_builder to avoid circular
dependencies.  spec_builder imports from here.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date
from enum import Enum


# ---------------------------------------------------------------------------
# SupplierBehaviour enum
# ---------------------------------------------------------------------------

class SupplierBehaviour(str, Enum):
    EXACT_MATCH        = "exact_match"
    PN_VARIANT         = "pn_variant"        # case / hyphen / space / suffix difference
    SUBSTITUTE         = "substitute"        # completely different part
    MISSING            = "missing"           # line omitted from quote
    MOQ_ABOVE_NEED     = "moq_above_need"    # MOQ > quantity_needed
    LEAD_TIME_TOO_LONG = "lead_time_too_long"
    PRICE_PER_LOT      = "price_per_lot"     # price stated per 100 or 1000 units
    AMBIGUOUS_PRICE    = "ambiguous_price"   # price cannot be parsed (None)
    MULTI_CURRENCY     = "multi_currency"    # INR or EUR instead of USD


# ---------------------------------------------------------------------------
# SupplierLineSpec dataclass (defined here so behaviours.py is self-contained)
# spec_builder re-exports it; callers may import from either module.
# ---------------------------------------------------------------------------

@dataclass
class BomLineSpec:
    part_number: str
    description: str
    quantity_needed: int
    need_by_date: date


@dataclass
class SupplierLineSpec:
    bom_line: "BomLineSpec"
    behaviour: SupplierBehaviour
    quoted_part_number: str
    unit_price: float | None
    currency: str           # "USD" | "INR" | "EUR"
    price_lot_size: int     # 1 = per unit, 100 or 1000 = per lot
    quantity_offered: int
    moq: int | None
    lead_time_days: int | None
    is_substitute: bool
    is_missing: bool        # if True, the line is omitted from the rendered quote


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PN_VARIANT_TRANSFORMS = [
    # (description, transform_fn)
    ("lowercase",                str.lower),
    ("uppercase",                str.upper),
    ("remove_hyphens",           lambda pn: pn.replace("-", "")),
    ("replace_hyphen_with_space", lambda pn: pn.replace("-", " ")),
    ("add_suffix_ND",            lambda pn: pn + "-ND"),    # Digi-Key style
    ("add_suffix_TR",            lambda pn: pn + "-TR"),    # tape-reel suffix
]

_SUBSTITUTE_SUFFIXES = ["A", "B", "X", "ALT", "GEN"]
_CURRENCIES_FOREIGN = ["INR", "EUR"]

# Approximate multipliers so the base USD price stays plausible when quoted in
# a foreign currency (spec_builder converts back to USD during expected-match
# computation via fixed FX rates from price_utils, but behaviours.py does not
# import price_utils — it only stores the raw foreign price).
_FX_USD_TO_FOREIGN = {
    "INR": 83.0,
    "EUR": 0.92,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def apply_behaviour(
    behaviour: SupplierBehaviour,
    bom_line: BomLineSpec,
    rng: random.Random,
    *,
    reference_date: date | None = None,
) -> SupplierLineSpec:
    """Return a SupplierLineSpec for *bom_line* according to *behaviour*.

    All randomness is driven by *rng* so results are deterministic for a
    fixed seed.
    """
    base_price = round(rng.uniform(0.05, 50.0), 4)
    reference_date = reference_date or date.today()
    days_until_need_by = (bom_line.need_by_date - reference_date).days
    max_base_lead = max(5, min(30, days_until_need_by))
    base_lead_time = rng.randint(5, max_base_lead)
    qty = bom_line.quantity_needed
    base_moq = min(rng.choice([1, 10, 25, 100]), qty)

    if behaviour == SupplierBehaviour.EXACT_MATCH:
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=bom_line.part_number,
            unit_price=base_price,
            currency="USD",
            price_lot_size=1,
            quantity_offered=qty,
            moq=base_moq,
            lead_time_days=base_lead_time,
            is_substitute=False,
            is_missing=False,
        )

    elif behaviour == SupplierBehaviour.PN_VARIANT:
        # Try transforms in shuffled order until we get a visually different pn.
        transforms_copy = list(_PN_VARIANT_TRANSFORMS)
        rng.shuffle(transforms_copy)
        variant_pn = bom_line.part_number
        for _, transform in transforms_copy:
            candidate = transform(bom_line.part_number)
            if candidate != bom_line.part_number:
                variant_pn = candidate
                break
        # Guaranteed fallback: lowercase always differs from a mixed/upper pn.
        if variant_pn == bom_line.part_number:
            variant_pn = bom_line.part_number.lower()
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=variant_pn,
            unit_price=base_price,
            currency="USD",
            price_lot_size=1,
            quantity_offered=qty,
            moq=base_moq,
            lead_time_days=base_lead_time,
            is_substitute=False,
            is_missing=False,
        )

    elif behaviour == SupplierBehaviour.SUBSTITUTE:
        suffix = rng.choice(_SUBSTITUTE_SUFFIXES)
        sub_pn = f"{bom_line.part_number}-{suffix}"
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=sub_pn,
            unit_price=base_price,
            currency="USD",
            price_lot_size=1,
            quantity_offered=qty,
            moq=base_moq,
            lead_time_days=base_lead_time,
            is_substitute=True,
            is_missing=False,
        )

    elif behaviour == SupplierBehaviour.MISSING:
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=bom_line.part_number,
            unit_price=None,
            currency="USD",
            price_lot_size=1,
            quantity_offered=0,
            moq=None,
            lead_time_days=None,
            is_substitute=False,
            is_missing=True,
        )

    elif behaviour == SupplierBehaviour.MOQ_ABOVE_NEED:
        moq_multiplier = rng.randint(2, 10)
        high_moq = qty * moq_multiplier
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=bom_line.part_number,
            unit_price=base_price,
            currency="USD",
            price_lot_size=1,
            quantity_offered=qty,
            moq=high_moq,
            lead_time_days=base_lead_time,
            is_substitute=False,
            is_missing=False,
        )

    elif behaviour == SupplierBehaviour.LEAD_TIME_TOO_LONG:
        min_long_lead = max(60, days_until_need_by + 1)
        long_lead = rng.randint(min_long_lead, 180)
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=bom_line.part_number,
            unit_price=base_price,
            currency="USD",
            price_lot_size=1,
            quantity_offered=qty,
            moq=base_moq,
            lead_time_days=long_lead,
            is_substitute=False,
            is_missing=False,
        )

    elif behaviour == SupplierBehaviour.PRICE_PER_LOT:
        lot_size = rng.choice([100, 1000])
        lot_price = round(base_price * lot_size, 4)
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=bom_line.part_number,
            unit_price=lot_price,
            currency="USD",
            price_lot_size=lot_size,
            quantity_offered=qty,
            moq=base_moq,
            lead_time_days=base_lead_time,
            is_substitute=False,
            is_missing=False,
        )

    elif behaviour == SupplierBehaviour.AMBIGUOUS_PRICE:
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=bom_line.part_number,
            unit_price=None,
            currency="USD",
            price_lot_size=1,
            quantity_offered=qty,
            moq=base_moq,
            lead_time_days=base_lead_time,
            is_substitute=False,
            is_missing=False,
        )

    elif behaviour == SupplierBehaviour.MULTI_CURRENCY:
        currency = rng.choice(_CURRENCIES_FOREIGN)
        fx = _FX_USD_TO_FOREIGN[currency]
        foreign_price = round(base_price * fx, 4)
        return SupplierLineSpec(
            bom_line=bom_line,
            behaviour=behaviour,
            quoted_part_number=bom_line.part_number,
            unit_price=foreign_price,
            currency=currency,
            price_lot_size=1,
            quantity_offered=qty,
            moq=base_moq,
            lead_time_days=base_lead_time,
            is_substitute=False,
            is_missing=False,
        )

    else:
        raise ValueError(f"Unknown behaviour: {behaviour!r}")
