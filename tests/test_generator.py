"""
tests/test_generator.py

Offline tests for the synthetic data generator — no LLM, no network.

Requirements: 16.1, 16.2  (§17.1, §17.2)

Test 1 — Determinism:
    build_case + render_quote run twice with seed=42 produce identical strings.

Test 2 — Spec fact coverage (parametrised over 5 cases):
    For every non-missing SupplierLineSpec, the rendered quote contains
    the quoted_part_number, unit_price, lead_time_days, and moq values.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

import pytest

from data_gen.behaviours import BomLineSpec
from data_gen.spec_builder import build_case
from data_gen.renderer import render_quote


# ---------------------------------------------------------------------------
# Shared BOM factory
# ---------------------------------------------------------------------------

def _make_bom_lines(n: int = 6, seed: int = 0) -> list[BomLineSpec]:
    """Return *n* deterministic BomLineSpec instances from a fixed pool."""
    rng = random.Random(seed)
    parts = [
        ("R0603-10R-1%",    "Resistor 10 Ohm 0603 SMD",           100),
        ("C0402-100NF-10V", "Capacitor 100 nF 0402 SMD",           200),
        ("ATmega328P-AU",   "8-bit AVR MCU 32KB Flash TQFP-32",     10),
        ("LM7805CT",        "5V Linear Voltage Regulator TO-220",    25),
        ("BC547B",          "NPN Transistor 45V 100mA TO-92",        50),
        ("SN74HC595N",      "8-bit Shift Register DIP-16",           30),
        ("MCP2551-I-P",     "CAN Bus Transceiver DIP-8",             15),
        ("AMS1117-3.3",     "3.3V LDO Regulator SOT-223",            40),
        ("STM32F103C8T6",   "32-bit ARM Cortex-M3 MCU LQFP-48",      5),
        ("74HC244D",        "Octal Buffer/Line Driver SO-20",        20),
    ]
    today = date.today()
    lines: list[BomLineSpec] = []
    for i in range(n):
        pn, desc, qty_base = parts[i % len(parts)]
        lines.append(
            BomLineSpec(
                part_number=f"{pn}-{i:02d}",
                description=desc,
                quantity_needed=qty_base + rng.randint(0, 50),
                need_by_date=today + timedelta(days=rng.randint(14, 90)),
            )
        )
    return lines


def _build_and_render(tier: str, seed: int) -> tuple[object, str]:
    """Return (CaseSpec, rendered_quote) for *tier* and *seed*."""
    rng = random.Random(seed)
    bom_lines = _make_bom_lines(n=8, seed=seed)
    spec = build_case(
        case_id=f"test_{tier}_{seed}",
        tier=tier,
        bom_lines=bom_lines,
        rng=rng,
        seed=seed,
    )
    return spec, render_quote(spec)


# ---------------------------------------------------------------------------
# Test 1 — Determinism
# Validates: Requirements 16.1, 16.2  (see §17.1)
# ---------------------------------------------------------------------------

def test_render_quote_deterministic_seed42() -> None:
    """Running build_case + render_quote twice with seed=42 must produce identical output."""
    quote_a = _build_and_render("medium", 42)[1]
    quote_b = _build_and_render("medium", 42)[1]
    assert quote_a == quote_b, (
        "render_quote is not deterministic: two runs with seed=42 produced different output"
    )


# ---------------------------------------------------------------------------
# Test 2 — Spec fact coverage
# Validates: Requirements 16.1, 16.2  (see §17.2)
# ---------------------------------------------------------------------------

# Five (tier, seed) pairs that together exercise all three tiers.
_CASE_PARAMS = [
    ("easy",   1),
    ("easy",   2),
    ("medium", 3),
    ("hard",   4),
    ("hard",   5),
]


@pytest.mark.parametrize("tier,seed", _CASE_PARAMS)
def test_spec_facts_appear_in_rendered_quote(tier: str, seed: int) -> None:
    """
    Every non-missing SupplierLineSpec fact must appear in the rendered quote.

    Checks (for each active line):
      - quoted_part_number  appears (case-insensitive)
      - unit_price          appears as a numeric substring
      - lead_time_days      appears as a numeric substring
      - moq                 appears as a numeric substring
    """
    spec, quote = _build_and_render(tier, seed)
    quote_lower = quote.lower()

    for sl in spec.supplier_lines:
        if sl.is_missing:
            # Missing lines are intentionally omitted from the quote.
            continue

        # --- part number ---
        assert sl.quoted_part_number.lower() in quote_lower, (
            f"[{tier}/seed={seed}] quoted_part_number {sl.quoted_part_number!r} "
            f"not found in rendered quote"
        )

        # --- unit_price ---
        if sl.unit_price is not None:
            # The renderer formats prices with _fmt_price which strips trailing
            # zeros: f"{price:.4f}".rstrip("0").rstrip("."). We reconstruct the
            # same formatted string and check for it in the quote.
            price_str = f"{sl.unit_price:.4f}".rstrip("0").rstrip(".")
            assert price_str in quote, (
                f"[{tier}/seed={seed}] unit_price {sl.unit_price!r} → {price_str!r} "
                f"not found in rendered quote"
            )

        # --- lead_time_days ---
        if sl.lead_time_days is not None:
            assert str(sl.lead_time_days) in quote, (
                f"[{tier}/seed={seed}] lead_time_days {sl.lead_time_days!r} "
                f"not found in rendered quote"
            )

        # --- moq ---
        if sl.moq is not None:
            assert str(sl.moq) in quote, (
                f"[{tier}/seed={seed}] moq {sl.moq!r} not found in rendered quote"
            )
