"""
data_gen/renderer.py

Renders a plain-text supplier quote from a CaseSpec using deterministic
string templates.  Three template sets correspond to the three difficulty
tiers (easy / medium / hard).

No LLM is called here.  The optional paraphrase pass lives in
paraphrase_guard.py.

Requirements: 11.6
"""

from __future__ import annotations

from data_gen.spec_builder import CaseSpec
from data_gen.behaviours import SupplierLineSpec


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fmt_price(line: SupplierLineSpec, currency_symbol: str = "$") -> str:
    """
    Format the price field for a supplier line.

    Rules:
    - unit_price is None → "To be confirmed"
    - price_lot_size > 1  → "<sym><price>/per <lot> units"  (lot pricing)
    - otherwise           → "<sym><price>"
    """
    if line.unit_price is None:
        return "To be confirmed"

    sym = _currency_symbol(line.currency)
    price_str = f"{line.unit_price:.4f}".rstrip("0").rstrip(".")

    if line.price_lot_size > 1:
        return f"{sym}{price_str} per {line.price_lot_size} units"

    return f"{sym}{price_str}"


def _currency_symbol(currency: str) -> str:
    return {"USD": "$", "EUR": "€", "INR": "₹"}.get(currency, currency + " ")


def _fmt_lead(line: SupplierLineSpec) -> str:
    if line.lead_time_days is None:
        return "TBD"
    return f"{line.lead_time_days} days"


def _fmt_moq(line: SupplierLineSpec) -> str:
    if line.moq is None:
        return "N/A"
    return str(line.moq)


def _active_lines(spec: CaseSpec) -> list[SupplierLineSpec]:
    """Return only supplier lines that are NOT missing."""
    return [sl for sl in spec.supplier_lines if not sl.is_missing]


# ---------------------------------------------------------------------------
# Easy template
# ---------------------------------------------------------------------------

_EASY_HEADER = """\
QUOTATION

Thank you for your inquiry. Please find our quotation below:

"""

_EASY_FOOTER = """
Please confirm your order at your earliest convenience.

Regards,
Sales Department
"""


def _render_easy(spec: CaseSpec) -> str:
    lines = []
    for idx, sl in enumerate(_active_lines(spec), start=1):
        price_str = _fmt_price(sl)
        lead_str = _fmt_lead(sl)
        moq_str = _fmt_moq(sl)
        line = (
            f"{idx}. Part: {sl.quoted_part_number}"
            f" | Desc: {sl.bom_line.description}"
            f" | Qty: {sl.quantity_offered}"
            f" | Unit Price: {price_str}"
            f" | Lead: {lead_str}"
            f" | MOQ: {moq_str}"
        )
        lines.append(line)
    return _EASY_HEADER + "\n".join(lines) + _EASY_FOOTER


# ---------------------------------------------------------------------------
# Medium template
# ---------------------------------------------------------------------------

# Label style is varied per line to increase diversity and exercise the
# agent's label-normalisation logic.
_MEDIUM_LABEL_STYLES = [
    # (part_label, price_label, lead_label, moq_label, qty_label)
    ("Ref",  "Unit Price", "Lead Time",   "MOQ",          "Quantity"),
    ("P/N",  "Price",      "Lead",        "Min Order",    "Qty"),
    ("Item", "Unit Price", "Lead Time",   "Minimum Qty",  "Quantity Offered"),
    ("PN",   "Price/Unit", "Delivery",    "MOQ",          "Qty"),
]

_MEDIUM_HEADER = """\
Dear Customer,

Please find attached our quotation in response to your RFQ.

"""

_MEDIUM_FOOTER = """
If you have any questions regarding this quotation, please do not hesitate to
contact us.

Best regards,
Sales Team
"""


def _render_medium(spec: CaseSpec) -> str:
    sections = []
    active = _active_lines(spec)
    n_styles = len(_MEDIUM_LABEL_STYLES)

    for idx, sl in enumerate(active, start=1):
        style = _MEDIUM_LABEL_STYLES[(idx - 1) % n_styles]
        part_lbl, price_lbl, lead_lbl, moq_lbl, qty_lbl = style

        price_str = _fmt_price(sl)
        lead_str = _fmt_lead(sl)
        moq_str = _fmt_moq(sl)

        # For non-USD lines, prefix with the currency code so the currency is
        # clearly stated in the quote text (e.g. "INR ₹4.15").
        # For USD, just show the dollar-sign price (e.g. "$0.05").
        if sl.currency != "USD":
            display_price = f"{sl.currency} {price_str}"
        else:
            display_price = price_str

        section = (
            f"Item {idx} - {part_lbl}: {sl.quoted_part_number}\n"
            f"  Description: {sl.bom_line.description}\n"
            f"  {qty_lbl}: {sl.quantity_offered} pcs\n"
            f"  {price_lbl}: {display_price}\n"
            f"  {lead_lbl}: {lead_str}\n"
            f"  {moq_lbl}: {moq_str} pieces"
        )
        sections.append(section)

    return _MEDIUM_HEADER + "\n\n".join(sections) + "\n" + _MEDIUM_FOOTER


# ---------------------------------------------------------------------------
# Hard template
# ---------------------------------------------------------------------------

_HARD_PREAMBLE = """\
Dear Valued Customer,

We are pleased to present our competitive quotation for your Bill of Materials
request received. Our team has carefully reviewed your requirements and we are
confident in our ability to supply the components listed below.

Please note that all prices are subject to availability at the time of order
confirmation. Payment terms are Net 30 days from invoice date. All shipments
are EXW our warehouse unless otherwise agreed in writing.

PRICING SCHEDULE
================
"""

_HARD_FOOTER = """\

TERMS AND CONDITIONS
--------------------
1. Prices are valid for 30 days from the date of this quotation.
2. Delivery lead times are estimates and may vary based on manufacturer
   production schedules.
3. All transactions are subject to our standard Terms and Conditions of Sale.
4. For volume pricing above the quantities listed, please contact your
   dedicated account manager.

SHIPPING AND LOGISTICS
----------------------
Standard shipping via FedEx Economy unless expedited service is requested.
Freight costs will be invoiced separately at cost.  Minimum order value for
free shipping: USD 500.00.

We appreciate your business and look forward to your order confirmation.

Warm regards,
Senior Sales Executive
Global Components Division
"""


def _render_hard(spec: CaseSpec) -> str:
    sections = []
    active = _active_lines(spec)

    for sl in active:
        price_str = _fmt_price(sl)
        lead_str = _fmt_lead(sl)
        moq_str = _fmt_moq(sl)

        currency_note = ""
        if sl.currency != "USD":
            currency_note = f"\nNote: Price quoted in {sl.currency}."

        # For price_per_lot, show a price-break table with two rows.
        if sl.price_lot_size > 1 and sl.unit_price is not None:
            sym = _currency_symbol(sl.currency)
            unit_equiv = sl.unit_price / sl.price_lot_size
            pricing_block = (
                f"Pricing:\n"
                f"  1-{sl.price_lot_size - 1} pcs: {sym}{unit_equiv:.4f} each (estimated)\n"
                f"  {sl.price_lot_size}+ pcs: {sym}{sl.unit_price:.4f}"
                f" per {sl.price_lot_size} units"
            )
        else:
            pricing_block = f"Price: {price_str}"

        section = (
            f"P/N: {sl.quoted_part_number}\n"
            f"Description: {sl.bom_line.description}\n"
            f"{pricing_block}\n"
            f"Quantity Offered: {sl.quantity_offered} pcs\n"
            f"Lead Time: {lead_str}\n"
            f"Minimum Order: {moq_str} pcs"
            f"{currency_note}"
        )
        sections.append(section)

    return _HARD_PREAMBLE + "\n\n".join(sections) + "\n" + _HARD_FOOTER


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_RENDERERS = {
    "easy":   _render_easy,
    "medium": _render_medium,
    "hard":   _render_hard,
}


def render_quote(spec: CaseSpec) -> str:
    """
    Render a plain-text supplier quote from a CaseSpec.

    - Lines where ``is_missing=True`` are omitted entirely (simulates the
      supplier not responding to that BOM item).
    - ``price_lot_size > 1`` causes per-lot pricing to be shown.
    - ``unit_price=None`` (ambiguous_price / missing) produces "To be confirmed".
    - ``multi_currency`` lines show the original foreign currency symbol.

    No LLM calls are made here.
    """
    renderer = _RENDERERS.get(spec.tier)
    if renderer is None:
        raise ValueError(f"Unknown tier {spec.tier!r}; expected 'easy', 'medium', or 'hard'")
    return renderer(spec)
