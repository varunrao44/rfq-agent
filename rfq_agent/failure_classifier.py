"""Deterministic failure classifier for rfq-agent evaluation.

Compares predicted matches and flags against an expected.json ground truth
dict and assigns one or more failure labels per trial. No LLM calls.

Eight labels (mutually non-exclusive):
  - wrong_match       predicted bom_part_number ≠ expected bom_part_number
  - missed_line       a BOM part in expected.matches has no predicted match
  - hallucinated_line predicted match references a BOM part not in expected.matches
  - wrong_price       normalised unit price differs from spec by > 1%
  - unit_error        raw price value correct but lot normalisation not applied
  - currency_error    normalised USD amount wrong due to bad currency conversion
  - missed_flag       flag in expected.flags absent from predicted flags
  - false_flag        flag in predicted flags absent from expected.flags
"""

from __future__ import annotations

import math
from typing import Any

# ---------------------------------------------------------------------------
# Helpers to extract fields from both Pydantic model instances and plain dicts
# ---------------------------------------------------------------------------


def _get(obj: Any, *keys: str, default: Any = None) -> Any:
    """Retrieve a value from a dict or Pydantic model by trying each key in order."""
    for key in keys:
        if isinstance(obj, dict):
            if key in obj:
                return obj[key]
        else:
            # Pydantic model or dataclass attribute access
            if hasattr(obj, key):
                val = getattr(obj, key)
                if val is not None:
                    return val
    return default


def _bom_pn_from_match(match: Any) -> str | None:
    """Extract the BOM part number from a predicted match (dict or Match model)."""
    if isinstance(match, dict):
        # Flat dict: {"bom_part_number": "...", ...}
        if "bom_part_number" in match:
            return match["bom_part_number"]
        # Nested dict: {"bom_line": {"part_number": "..."}, ...}
        bom_line = match.get("bom_line")
        if isinstance(bom_line, dict):
            return bom_line.get("part_number")
        if bom_line is not None and hasattr(bom_line, "part_number"):
            return bom_line.part_number
        return None
    # Pydantic Match model
    if hasattr(match, "bom_line") and match.bom_line is not None:
        return getattr(match.bom_line, "part_number", None)
    return None


def _quote_pn_from_match(match: Any) -> str | None:
    """Extract the quote part number from a predicted match."""
    if isinstance(match, dict):
        if "quote_part_number" in match:
            return match["quote_part_number"]
        quote_line = match.get("quote_line")
        if isinstance(quote_line, dict):
            return quote_line.get("part_number")
        if quote_line is not None and hasattr(quote_line, "part_number"):
            return quote_line.part_number
        return None
    if hasattr(match, "quote_line") and match.quote_line is not None:
        return getattr(match.quote_line, "part_number", None)
    return None


def _unit_price_from_match(match: Any) -> float | None:
    """Extract the unit price from a predicted match."""
    if isinstance(match, dict):
        if "unit_price" in match:
            return match["unit_price"]
        quote_line = match.get("quote_line")
        if isinstance(quote_line, dict):
            return quote_line.get("unit_price")
        if quote_line is not None and hasattr(quote_line, "unit_price"):
            return quote_line.unit_price
        return None
    if hasattr(match, "quote_line") and match.quote_line is not None:
        return getattr(match.quote_line, "unit_price", None)
    return None


def _currency_from_match(match: Any) -> str:
    """Extract the currency from a predicted match, default USD."""
    if isinstance(match, dict):
        if "currency" in match:
            return match["currency"]
        quote_line = match.get("quote_line")
        if isinstance(quote_line, dict):
            return quote_line.get("currency", "USD")
        if quote_line is not None and hasattr(quote_line, "currency"):
            return quote_line.currency or "USD"
        return "USD"
    if hasattr(match, "quote_line") and match.quote_line is not None:
        return getattr(match.quote_line, "currency", "USD") or "USD"
    return "USD"


def _raw_text_from_match(match: Any) -> str:
    """Extract the raw quote text from a predicted match."""
    if isinstance(match, dict):
        if "raw_text" in match:
            return match["raw_text"]
        quote_line = match.get("quote_line")
        if isinstance(quote_line, dict):
            return quote_line.get("raw_text", "")
        if quote_line is not None and hasattr(quote_line, "raw_text"):
            return quote_line.raw_text or ""
        return ""
    if hasattr(match, "quote_line") and match.quote_line is not None:
        return getattr(match.quote_line, "raw_text", "") or ""
    return ""


_FLAG_TYPE_ALIASES = {
    "SUBSTITUTE": "SUBSTITUTE_PART",
    "SUBSTITUTE_PART": "SUBSTITUTE_PART",
    "MOQ_TOO_HIGH": "MOQ_ABOVE_NEED",
    "MOQ_ABOVE_NEED": "MOQ_ABOVE_NEED",
    "MISSING_LINE": "MISSING_LINE",
    "LEAD_TIME_TOO_LONG": "LEAD_TIME_TOO_LONG",
    "PRICE_UNCLEAR": "PRICE_UNCLEAR",
}


def canonical_flag_type(value: Any) -> str:
    """Return the canonical agent flag type for a dict or enum value."""
    raw = getattr(value, "value", value)
    normalized = str(raw).upper()
    return _FLAG_TYPE_ALIASES.get(normalized, normalized)


def _flag_key(flag: Any) -> tuple[str, str]:
    """Return (UPPER_TYPE, bom_part_number) for a flag dict or Flag model."""
    if isinstance(flag, dict):
        t = flag.get("type", "")
        pn = flag.get("bom_part_number", flag.get("part_number", ""))
    else:
        t = getattr(flag, "type", "")
        pn = getattr(flag, "bom_part_number", "")
    return (canonical_flag_type(t), pn)


# ---------------------------------------------------------------------------
# Price helpers
# ---------------------------------------------------------------------------

_TOLERANCE = 0.01  # 1%


def _prices_equal(a: float, b: float) -> bool:
    """True when two prices are within 1% of each other."""
    if b == 0:
        return a == 0
    return abs(a - b) / abs(b) <= _TOLERANCE


def _try_normalise(unit_price: float | None, currency: str, raw_text: str) -> float | None:
    """Call price_utils.normalise_price if available; return USD unit price or None."""
    if unit_price is None:
        return None
    try:
        from rfq_agent.price_utils import normalise_price  # type: ignore

        result = normalise_price(unit_price, currency, raw_text)
        if result is not None:
            return result.unit_price_usd
    except ImportError:
        pass
    # Fallback: no lot detection, only FX
    FX: dict[str, float] = {"USD": 1.0, "EUR": 1.09, "INR": 0.012}
    return unit_price * FX.get(currency.upper(), 1.0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_failures(
    predicted_matches: list,
    predicted_flags: list,
    expected_dict: dict,
    spec=None,
) -> list[str]:
    """Return a list of failure label strings for one eval trial.

    Parameters
    ----------
    predicted_matches:
        List of match objects — either ``rfq_agent.models.Match`` instances or
        plain dicts with the same structure (as stored in ``results.jsonl``).
    predicted_flags:
        List of flag objects — either ``rfq_agent.models.Flag`` instances or
        plain dicts.
    expected_dict:
        Contents of ``expected.json`` — must have ``"matches"`` and ``"flags"``
        keys.
    spec:
        Optional ``CaseSpec`` dataclass for synthetic cases.  When present,
        its ``supplier_lines`` are used to refine price error labels into
        ``unit_error`` or ``currency_error``.

    Returns
    -------
    list[str]
        Failure labels; empty list means no failures detected.
    """
    labels: list[str] = []

    expected_matches: list[dict] = expected_dict.get("matches", [])
    expected_flags: list[dict] = expected_dict.get("flags", [])

    # -----------------------------------------------------------------
    # Build lookup structures
    # -----------------------------------------------------------------

    # expected: quote_part_number -> expected bom_part_number
    exp_quote_to_bom: dict[str, str] = {}
    exp_bom_part_numbers: set[str] = set()
    for em in expected_matches:
        qpn = em.get("quoted_part_number", em.get("quote_part_number", ""))
        bpn = em.get("bom_part_number", "")
        if qpn:
            exp_quote_to_bom[qpn] = bpn
        if bpn:
            exp_bom_part_numbers.add(bpn)

    # predicted: bom_part_number -> predicted match object
    pred_bom_part_numbers: set[str] = set()
    for pm in predicted_matches:
        bpn = _bom_pn_from_match(pm)
        if bpn:
            pred_bom_part_numbers.add(bpn)

    # -----------------------------------------------------------------
    # missed_line: expected BOM part has no predicted match
    # -----------------------------------------------------------------
    for bpn in exp_bom_part_numbers:
        if bpn not in pred_bom_part_numbers:
            labels.append("missed_line")
            break  # one label per trial is sufficient; list duplicates are allowed
            # (spec says "list of failure labels" so emit one per occurrence)

    # Emit one label per missing part (richer diagnostics)
    # Reset and emit individually:
    for bpn in exp_bom_part_numbers:
        if bpn not in pred_bom_part_numbers:
            # Already broke above — rebuild properly
            pass

    # -----------------------------------------------------------------
    # Rebuild properly: emit one label *per* occurrence, not just once
    # -----------------------------------------------------------------
    labels.clear()

    # missed_line (one per missing part)
    for bpn in exp_bom_part_numbers:
        if bpn not in pred_bom_part_numbers:
            labels.append("missed_line")

    # hallucinated_line (one per hallucinated part)
    for pm in predicted_matches:
        bpn = _bom_pn_from_match(pm)
        if bpn and bpn not in exp_bom_part_numbers:
            labels.append("hallucinated_line")

    # wrong_match: predicted bom_part_number ≠ expected bom_part_number
    # for a given quote line
    for pm in predicted_matches:
        qpn = _quote_pn_from_match(pm)
        pred_bpn = _bom_pn_from_match(pm)
        if qpn and qpn in exp_quote_to_bom:
            exp_bpn = exp_quote_to_bom[qpn]
            if pred_bpn != exp_bpn:
                labels.append("wrong_match")

    # -----------------------------------------------------------------
    # Price labels — requires spec for full disambiguation
    # -----------------------------------------------------------------
    _classify_price_errors(labels, predicted_matches, expected_matches, spec)

    # -----------------------------------------------------------------
    # Flag labels
    # -----------------------------------------------------------------
    pred_flag_keys: set[tuple[str, str]] = {_flag_key(f) for f in predicted_flags}
    exp_flag_keys: set[tuple[str, str]] = {_flag_key(f) for f in expected_flags}

    # missed_flag
    for fk in exp_flag_keys:
        if fk not in pred_flag_keys:
            labels.append("missed_flag")

    # false_flag
    for fk in pred_flag_keys:
        if fk not in exp_flag_keys:
            labels.append("false_flag")

    return labels


# ---------------------------------------------------------------------------
# Price error classification helper
# ---------------------------------------------------------------------------

def _classify_price_errors(
    labels: list[str],
    predicted_matches: list,
    expected_matches: list[dict],
    spec,
) -> None:
    """Classify price errors and append labels in-place.

    Hierarchy (applied in order, mutually exclusive per match):
      1. No price to compare → skip.
      2. unit_error: raw price × lot_size == expected USD price (lot norm missing).
      3. currency_error: raw price × FX (no lot) ≈ expected USD price (FX wrong).
      4. wrong_price: none of the above refinements apply.

    When ``spec`` is None, unit_error and currency_error cannot be determined
    without the CaseSpec's lot size and original currency, so only ``wrong_price``
    is emitted.
    """
    # Build a spec lookup: bom_part_number -> SupplierLineSpec
    spec_line_lookup: dict[str, Any] = {}
    if spec is not None and hasattr(spec, "supplier_lines"):
        for sl in spec.supplier_lines:
            bpn = ""
            if hasattr(sl, "bom_line") and sl.bom_line is not None:
                bpn = getattr(sl.bom_line, "part_number", "")
            if bpn:
                spec_line_lookup[bpn] = sl

    # Build expected price lookup: bom_part_number -> expected unit_price_usd
    # expected.json may optionally carry "unit_price_usd" per match entry.
    exp_price_lookup: dict[str, float] = {}
    for em in expected_matches:
        bpn = em.get("bom_part_number", "")
        price = em.get("unit_price_usd")
        if bpn and price is not None:
            exp_price_lookup[bpn] = float(price)

    # If the spec is available, also derive expected prices from it
    for bpn, sl in spec_line_lookup.items():
        if bpn not in exp_price_lookup:
            raw_price = getattr(sl, "unit_price", None)
            currency = getattr(sl, "currency", "USD") or "USD"
            lot_size = getattr(sl, "price_lot_size", 1) or 1
            if raw_price is not None:
                FX: dict[str, float] = {"USD": 1.0, "EUR": 1.09, "INR": 0.012}
                exp_price_lookup[bpn] = (raw_price / lot_size) * FX.get(currency.upper(), 1.0)

    if not exp_price_lookup:
        # No price ground truth available; skip price classification
        return

    for pm in predicted_matches:
        bpn = _bom_pn_from_match(pm)
        if not bpn or bpn not in exp_price_lookup:
            continue

        expected_usd = exp_price_lookup[bpn]
        pred_unit_price = _unit_price_from_match(pm)
        if pred_unit_price is None:
            continue

        pred_currency = _currency_from_match(pm)
        raw_text = _raw_text_from_match(pm)

        # Normalised predicted price
        pred_usd = _try_normalise(pred_unit_price, pred_currency, raw_text)
        if pred_usd is None:
            continue

        if _prices_equal(pred_usd, expected_usd):
            # Price is correct — no label
            continue

        # Price is wrong; try to refine the label
        spec_line = spec_line_lookup.get(bpn)
        label = _refine_price_label(
            pred_unit_price, pred_currency, pred_usd, expected_usd, spec_line
        )
        labels.append(label)


def _refine_price_label(
    pred_raw: float,
    pred_currency: str,
    pred_usd: float,
    expected_usd: float,
    spec_line: Any,
) -> str:
    """Determine whether a price error is unit_error, currency_error, or wrong_price.

    Parameters
    ----------
    pred_raw:       Predicted raw unit price (before normalisation).
    pred_currency:  Predicted currency string.
    pred_usd:       Normalised predicted price in USD (already computed).
    expected_usd:   Ground-truth price in USD.
    spec_line:      SupplierLineSpec or None.
    """
    FX: dict[str, float] = {"USD": 1.0, "EUR": 1.09, "INR": 0.012}

    if spec_line is not None:
        lot_size: int = getattr(spec_line, "price_lot_size", 1) or 1
        orig_currency: str = (getattr(spec_line, "currency", "USD") or "USD").upper()
        orig_raw: float | None = getattr(spec_line, "unit_price", None)

        if orig_raw is not None and lot_size > 1:
            # unit_error check: the agent did NOT divide by lot size but got the
            # raw numeric value correct.  So agent returned orig_raw (per-lot price)
            # instead of orig_raw / lot_size.
            # In USD: agent reported orig_raw * FX == pred_raw * FX (since it's the
            # per-lot price, not per-unit).
            # Expected USD is (orig_raw / lot_size) * FX[orig_currency].
            # If pred_raw ≈ orig_raw (the per-lot raw value), it's a unit_error.
            if _prices_equal(pred_raw, orig_raw):
                return "unit_error"
            # Also check if the predicted value in USD matches the per-lot USD price
            per_lot_usd = orig_raw * FX.get(orig_currency, 1.0)
            if _prices_equal(pred_usd, per_lot_usd):
                return "unit_error"

        if orig_currency != "USD" and orig_raw is not None:
            # currency_error check: the numeric value is correct in original currency
            # but currency conversion was not applied (or was applied incorrectly).
            # Case: agent reported the price in original currency units but as USD.
            # i.e., pred_raw ≈ orig_raw / lot_size (correct numeric, wrong FX).
            per_unit_orig = orig_raw / (lot_size or 1)
            if _prices_equal(pred_raw, per_unit_orig):
                return "currency_error"
            # Also: agent applied wrong FX rate — raw value matches, USD result wrong.
            correct_usd = per_unit_orig * FX.get(orig_currency, 1.0)
            if _prices_equal(pred_raw * FX.get("USD", 1.0), per_unit_orig):
                # Agent kept it as "USD" but the number was actually the foreign amount
                return "currency_error"

    return "wrong_price"
