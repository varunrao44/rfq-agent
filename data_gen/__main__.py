"""
data_gen/__main__.py

CLI entry point for the synthetic data generator.

Usage
-----
    python -m data_gen generate --seed 42 --out data/synthetic/ [--paraphrase] [--model gemini-2.0-flash]

Algorithm
---------
1.  Create a seeded random.Random(seed) instance.
2.  Sample 4 distinct BOM subsets from data_gen.parts_pool.PARTS_POOL
    (each BOM = 30–40 lines drawn without replacement, varied between BOMs).
3.  For each tier (easy, medium, hard) × 4 BOMs × 5 cases per BOM/tier
    = 60 cases total:
      a. Call build_case(case_id, tier, bom_lines, rng) → CaseSpec
      b. Call render_quote(spec)                         → quote_text
      c. If --paraphrase: call paraphrase_with_guard(quote_text, spec, model)
      d. Call write_case(spec, quote_text, out_dir)
4.  Sample 15 cases uniformly (using rng) for review.
5.  Call write_review_markdown(sampled_cases, review_path).

Safety
------
Refuses to write to any path that contains "data/cases" to prevent overwriting
the Phase 1 gold cases.  Requirements: 11.1, 11.8, 11.9.

Determinism
-----------
All randomness flows through the single random.Random(seed) instance.
No random.random() global calls are used.
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import date, timedelta
from pathlib import Path

from data_gen.behaviours import BomLineSpec
from data_gen.parts_pool import PARTS_POOL
from data_gen.renderer import render_quote
from data_gen.spec_builder import CaseSpec, build_case
from data_gen.writer import write_case, write_review_markdown

# ---------------------------------------------------------------------------
# BOM generation helpers
# ---------------------------------------------------------------------------

# Number of distinct BOMs to generate.
_N_BOMS = 4

# BOM size range (lines drawn without replacement from PARTS_POOL).
_BOM_MIN = 30
_BOM_MAX = 40

# Difficulty tiers to generate.
_TIERS = ("easy", "medium", "hard")

# Cases per BOM per tier (4 BOMs × 3 tiers × 5 = 60 total).
_CASES_PER_BOM_TIER = 5

# Total cases per tier (4 BOMs × 5 = 20).
_CASES_PER_TIER = _N_BOMS * _CASES_PER_BOM_TIER

# Number of cases to sample for the review file.
_REVIEW_SAMPLE_SIZE = 15

# Review file path (relative to cwd, not to out_dir).
_REVIEW_PATH = Path("review/needs_human_check.md")

# Base date used for need_by_date generation (deterministically offset by rng).
_BASE_DATE = date(2026, 12, 14)


def _make_bom_line(part: dict, rng: random.Random) -> BomLineSpec:
    """Convert a parts_pool entry into a BomLineSpec with randomised quantity
    and need-by date.

    All randomness goes through *rng* so the output is deterministic.
    """
    quantity = rng.randint(50, 500)
    lead_offset = rng.randint(14, 90)  # days from base date
    need_by = _BASE_DATE + timedelta(days=lead_offset)
    return BomLineSpec(
        part_number=part["part_number"],
        description=part["description"],
        quantity_needed=quantity,
        need_by_date=need_by,
    )


def _sample_boms(rng: random.Random) -> list[list[BomLineSpec]]:
    """Sample _N_BOMS distinct BOM subsets from PARTS_POOL.

    Each BOM is 30–40 lines drawn without replacement.  The BOMs are varied
    so they do not share the same pool slice (we shuffle pool indices first
    and slice into non-overlapping windows where possible).

    Returns a list of _N_BOMS lists of BomLineSpec.
    """
    if len(PARTS_POOL) < _BOM_MAX:
        raise RuntimeError(
            f"PARTS_POOL has only {len(PARTS_POOL)} entries; "
            f"need at least {_BOM_MAX} for a single BOM."
        )

    # Shuffle pool indices once so the selection order is seeded.
    indices = list(range(len(PARTS_POOL)))
    rng.shuffle(indices)

    boms: list[list[BomLineSpec]] = []
    offset = 0
    for bom_idx in range(_N_BOMS):
        # Vary BOM size deterministically.
        size = rng.randint(_BOM_MIN, _BOM_MAX)

        # We may not have enough non-overlapping pool entries for all BOMs,
        # so wrap around with a fresh shuffle to keep things varied.
        if offset + size > len(indices):
            rng.shuffle(indices)
            offset = 0

        selected_indices = indices[offset : offset + size]
        offset += size

        bom_lines = [
            _make_bom_line(PARTS_POOL[i], rng) for i in selected_indices
        ]
        boms.append(bom_lines)

    return boms


# ---------------------------------------------------------------------------
# Safety guard
# ---------------------------------------------------------------------------

_FORBIDDEN_SUBSTR = "data/cases"


def _check_safe_output_path(out_dir: Path) -> None:
    """Refuse to write to any path that contains 'data/cases'.

    This protects the Phase 1 gold cases from being overwritten.
    Raises SystemExit with a descriptive message if the check fails.
    """
    # Normalise to a POSIX string for substring matching.
    path_str = out_dir.resolve().as_posix()
    if _FORBIDDEN_SUBSTR in path_str:
        sys.exit(
            f"[data_gen] ERROR: output path '{out_dir}' resolves to "
            f"'{path_str}', which contains '{_FORBIDDEN_SUBSTR}'.\n"
            "The generator must never write to data/cases/ to protect the "
            "Phase 1 gold eval set.  Please choose a different --out path "
            "(e.g. data/synthetic/)."
        )


# ---------------------------------------------------------------------------
# Core generation logic
# ---------------------------------------------------------------------------

def run_generate(args: argparse.Namespace) -> None:
    """Execute the generate sub-command."""
    out_dir = Path(args.out)

    # Safety: refuse to touch data/cases/.
    _check_safe_output_path(out_dir)

    # Single seeded RNG — all randomness flows through this instance.
    rng = random.Random(args.seed)

    print(f"[data_gen] seed={args.seed}  out={out_dir}  paraphrase={args.paraphrase}")

    # 1. Sample 4 distinct BOMs.
    boms = _sample_boms(rng)
    print(f"[data_gen] Generated {len(boms)} BOMs "
          f"({[len(b) for b in boms]} lines each)")

    # 2. Generate cases: tier × BOM × cases-per-BOM-tier.
    all_cases: list[CaseSpec] = []

    for tier in _TIERS:
        tier_counter = 1
        for bom_idx, bom_lines in enumerate(boms):
            for case_num in range(_CASES_PER_BOM_TIER):
                case_id = f"case_{tier}_{tier_counter:03d}"
                tier_counter += 1

                spec = build_case(
                    case_id=case_id,
                    tier=tier,
                    bom_lines=bom_lines,
                    rng=rng,
                    seed=args.seed,
                    reference_date=_BASE_DATE,
                )

                quote_text = render_quote(spec)

                if args.paraphrase:
                    from data_gen.paraphrase_guard import paraphrase_with_guard  # noqa: PLC0415
                    quote_text = paraphrase_with_guard(
                        quote_text, spec, args.model
                    )

                write_case(spec, quote_text, out_dir)
                all_cases.append(spec)

                if len(all_cases) % 10 == 0:
                    print(f"[data_gen] {len(all_cases)}/60 cases written …")

    print(f"[data_gen] All {len(all_cases)} cases written to {out_dir}")

    # 3. Sample 15 cases for the review file.
    review_cases = rng.sample(all_cases, _REVIEW_SAMPLE_SIZE)

    write_review_markdown(review_cases, _REVIEW_PATH)
    print(f"[data_gen] Review file written to {_REVIEW_PATH}")


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m data_gen",
        description="Synthetic RFQ eval-case generator.",
    )
    subparsers = parser.add_subparsers(dest="command")

    gen = subparsers.add_parser(
        "generate",
        help="Generate synthetic eval cases.",
    )
    gen.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Integer seed for reproducible output.",
    )
    gen.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output directory for generated cases (e.g. data/synthetic/).",
    )
    gen.add_argument(
        "--paraphrase",
        action="store_true",
        default=False,
        help="Apply an LLM paraphrase pass after template rendering.",
    )
    gen.add_argument(
        "--model",
        type=str,
        default="gemini-2.0-flash",
        help="LLM model name to use for paraphrasing (default: gemini-2.0-flash).",
    )

    args = parser.parse_args()

    if args.command == "generate":
        run_generate(args)
    elif args.command is None:
        parser.print_help()
        sys.exit(1)
    else:
        parser.error(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    main()
