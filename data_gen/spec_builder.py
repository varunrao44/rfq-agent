"""
data_gen/spec_builder.py

Defines CaseSpec and assembles it from BOM lines + a tier label.

BomLineSpec and SupplierLineSpec are defined in data_gen/behaviours.py and
re-exported here so callers can import everything from one place:

    from data_gen.spec_builder import BomLineSpec, SupplierLineSpec, CaseSpec, build_case

Ground truth (expected_matches, expected_flags) is computed entirely from the
CaseSpec fields — no LLM is involved.  Requirements 11.4, 11.5.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from data_gen.behaviours import (
    BomLineSpec,          # re-exported
    SupplierBehaviour,
    SupplierLineSpec,     # re-exported
    apply_behaviour,
)

# ---------------------------------------------------------------------------
# Fixed FX rates (source: ECB, 2025-07-01) — mirrors rfq_agent/price_utils.py
# Used here only to convert foreign-currency prices to USD in expected_matches.
# ---------------------------------------------------------------------------
_FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.09,
    "INR": 0.012,
}


# ---------------------------------------------------------------------------
# CaseSpec
# ---------------------------------------------------------------------------

@dataclass
class CaseSpec:
    case_id: str
    tier: Literal["easy", "medium", "hard"]
    seed: int
    bom_lines: list[BomLineSpec]
    supplier_lines: list[SupplierLineSpec]
    expected_matches: list[dict]
    expected_flags: list[dict]


# ---------------------------------------------------------------------------
# Tier configuration
# ---------------------------------------------------------------------------

# "Messy" behaviours are everything except EXACT_MATCH.
_MESSY_BEHAVIOURS: list[SupplierBehaviour] = [
    b for b in SupplierBehaviour if b != SupplierBehaviour.EXACT_MATCH
]

# Maximum number of messy behaviours per tier.  Hard has no upper limit so we
# use a large sentinel value.
_TIER_MAX_MESSY: dict[str, int] = {
    "easy":   2,
    "medium": 5,
    "hard":   999,  # effectively unlimited
}

# Minimum number of messy behaviours per tier (used to satisfy "6+" for hard).
_TIER_MIN_MESSY: dict[str, int] = {
    "easy":   0,
    "medium": 3,
    "hard":   6,
}


def _select_behaviours(
    tier: str,
    n_lines: int,
    rng: random.Random,
) -> list[SupplierBehaviour]:
    """
    Return a list of length *n_lines* assigning one behaviour per BOM line.

    Strategy:
    1. Shuffle the messy-behaviour pool deterministically.
    2. Take min(max_messy, n_lines) messy behaviours from the front.
       For 'hard', ensure at least 6 messy behaviours if n_lines permits.
    3. Fill remaining slots with EXACT_MATCH.
    """
    max_messy = _TIER_MAX_MESSY[tier]
    min_messy = _TIER_MIN_MESSY[tier]

    # Build the pool: repeat messy behaviours enough times to cover any BOM size.
    pool = (_MESSY_BEHAVIOURS * ((n_lines // len(_MESSY_BEHAVIOURS)) + 2))[:n_lines]
    rng.shuffle(pool)

    # Clamp to tier limits
    n_messy = min(max_messy, n_lines)
    # For hard tier, guarantee at least min_messy if n_lines allows
    n_messy = max(n_messy, min(min_messy, n_lines))

    behaviours = pool[:n_messy] + [SupplierBehaviour.EXACT_MATCH] * (n_lines - n_messy)
    return behaviours


# ---------------------------------------------------------------------------
# Expected output helpers
# ---------------------------------------------------------------------------

def _unit_price_usd(line: SupplierLineSpec) -> float | None:
    """Convert a supplier line's price to per-unit USD."""
    if line.unit_price is None:
        return None
    fx = _FX_TO_USD.get(line.currency, 1.0)
    per_unit = line.unit_price / line.price_lot_size
    return round(per_unit * fx, 6)


def _build_expected_matches(supplier_lines: list[SupplierLineSpec]) -> list[dict]:
    """
    One dict per non-missing supplier line:
        {
            "bom_part_number":    str,
            "quoted_part_number": str,
            "unit_price_usd":     float | None,
            "is_substitute":      bool,
        }
    """
    matches = []
    for line in supplier_lines:
        if line.is_missing:
            continue
        matches.append(
            {
                "bom_part_number":    line.bom_line.part_number,
                "quoted_part_number": line.quoted_part_number,
                "unit_price_usd":     _unit_price_usd(line),
                "is_substitute":      line.is_substitute,
            }
        )
    return matches


# Behaviours that generate a flag entry
_FLAG_BEHAVIOURS: dict[SupplierBehaviour, str] = {
    SupplierBehaviour.MOQ_ABOVE_NEED:     "moq_too_high",
    SupplierBehaviour.LEAD_TIME_TOO_LONG: "lead_time_too_long",
    SupplierBehaviour.MISSING:            "missing_line",
    SupplierBehaviour.SUBSTITUTE:         "substitute",
    SupplierBehaviour.AMBIGUOUS_PRICE:    "price_unclear",
}


def _build_expected_flags(supplier_lines: list[SupplierLineSpec]) -> list[dict]:
    """
    Build the expected flags list from supplier line behaviours.

    Flag schema per behaviour:
      moq_above_need     → {"type": "moq_too_high",        "part_number": "..."}
      lead_time_too_long → {"type": "lead_time_too_long",  "part_number": "..."}
      missing            → {"type": "missing_line",        "part_number": "..."}
      substitute         → {"type": "substitute",          "part_number": "..."}
      ambiguous_price    → {"type": "price_unclear",       "part_number": "..."}
    """
    flags = []
    for line in supplier_lines:
        flag_type = _FLAG_BEHAVIOURS.get(line.behaviour)
        if flag_type is not None:
            flags.append(
                {
                    "type":        flag_type,
                    "part_number": line.bom_line.part_number,
                }
            )
    return flags


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_case(
    case_id: str,
    tier: Literal["easy", "medium", "hard"],
    bom_lines: list[BomLineSpec],
    rng: random.Random,
    *,
    seed: int = 0,
    reference_date: date | None = None,
) -> CaseSpec:
    """
    Assemble a CaseSpec for *case_id* at the given *tier*.

    Parameters
    ----------
    case_id:
        Unique identifier string (e.g. "case_easy_001").  Caller is responsible
        for uniqueness.
    tier:
        "easy" (≤2 messy behaviours), "medium" (3–5), or "hard" (≥6).
    bom_lines:
        The BOM lines to include in this case.
    rng:
        A seeded random.Random instance.  All randomness goes through this so
        output is deterministic for a fixed seed.
    seed:
        The seed value to record in the CaseSpec for traceability.  Does not
        affect the rng (the caller already seeded it).

    Returns
    -------
    CaseSpec with expected_matches and expected_flags derived entirely from the
    spec itself — no LLM call is made here.
    """
    if tier not in ("easy", "medium", "hard"):
        raise ValueError(f"tier must be 'easy', 'medium', or 'hard'; got {tier!r}")

    # 1. Select one behaviour per BOM line
    behaviours = _select_behaviours(tier, len(bom_lines), rng)

    # 2. Apply each behaviour to produce a SupplierLineSpec
    supplier_lines: list[SupplierLineSpec] = []
    for bom_line, behaviour in zip(bom_lines, behaviours):
        s_line = apply_behaviour(
            behaviour,
            bom_line,
            rng,
            reference_date=reference_date,
        )
        supplier_lines.append(s_line)

    # 3. Derive expected outputs from the spec (never from an LLM)
    expected_matches = _build_expected_matches(supplier_lines)
    expected_flags   = _build_expected_flags(supplier_lines)

    return CaseSpec(
        case_id=case_id,
        tier=tier,
        seed=seed,
        bom_lines=bom_lines,
        supplier_lines=supplier_lines,
        expected_matches=expected_matches,
        expected_flags=expected_flags,
    )
