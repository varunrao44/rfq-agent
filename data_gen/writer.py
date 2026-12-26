"""
data_gen/writer.py

Writes generated case files to disk and produces the human-review Markdown table.

Public functions
----------------
write_case(case, quote_text, out_dir)
    Creates out_dir / case.case_id / and writes bom.csv, quote.txt,
    expected.json.  Ground truth is derived from the CaseSpec — no LLM.

write_review_markdown(sampled_cases, path)
    Writes a Markdown table of sampled CaseSpec objects to *path* for manual
    spot-check.  Requirements 11.5, 11.7.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from data_gen.spec_builder import CaseSpec


# ---------------------------------------------------------------------------
# write_case
# ---------------------------------------------------------------------------

def write_case(case: CaseSpec, quote_text: str, out_dir: Path) -> None:
    """Write all three case files to out_dir / case.case_id /.

    Creates the directory if it does not exist.  Overwrites any existing files
    so that re-running the generator with the same seed is idempotent.

    Files written
    -------------
    bom.csv       — buyer's BOM (part_number, description, quantity_needed,
                    need_by_date)
    quote.txt     — rendered quote text (verbatim, as supplied by caller)
    expected.json — ground truth derived from case.expected_matches and
                    case.expected_flags; never inferred by an LLM
    """
    case_dir = out_dir / case.case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    # --- bom.csv -----------------------------------------------------------
    _write_bom_csv(case, case_dir / "bom.csv")

    # --- quote.txt ---------------------------------------------------------
    (case_dir / "quote.txt").write_text(quote_text, encoding="utf-8")

    # --- expected.json -----------------------------------------------------
    _write_expected_json(case, case_dir / "expected.json")


def _write_bom_csv(case: CaseSpec, path: Path) -> None:
    """Write the buyer's BOM as a CSV file."""
    fieldnames = ["part_number", "description", "quantity_needed", "need_by_date"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for line in case.bom_lines:
            writer.writerow(
                {
                    "part_number":     line.part_number,
                    "description":     line.description,
                    "quantity_needed": line.quantity_needed,
                    "need_by_date":    line.need_by_date.isoformat(),
                }
            )


def _write_expected_json(case: CaseSpec, path: Path) -> None:
    """Write the ground-truth expected.json derived from the CaseSpec."""
    payload = {
        "case_id": case.case_id,
        "tier":    case.tier,
        "matches": case.expected_matches,
        "flags":   case.expected_flags,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# write_review_markdown
# ---------------------------------------------------------------------------

def write_review_markdown(sampled_cases: list[CaseSpec], path: Path) -> None:
    """Write a Markdown table of *sampled_cases* to *path*.

    The file starts with a header explaining the purpose of the table, then
    contains one row per case with columns:
        Case ID | Tier | BOM Part Count | Behaviours Applied | Quote Excerpt

    "Quote Excerpt" is derived from the first supplier line's part number and
    behaviour (since quote_text is not available here).

    The parent directory is created if it does not exist.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Cases Requiring Human Review",
        "",
        "This table lists 15 randomly sampled synthetic cases for manual spot-check.",
        "",
        "| Case ID | Tier | BOM Part Count | Behaviours Applied | Quote Excerpt |",
        "|---|---|---|---|---|",
    ]

    for case in sampled_cases:
        behaviours_applied = _behaviours_applied(case)
        quote_excerpt = _quote_excerpt(case)
        lines.append(
            f"| {case.case_id} "
            f"| {case.tier} "
            f"| {len(case.bom_lines)} "
            f"| {behaviours_applied} "
            f"| {quote_excerpt} |"
        )

    lines.append("")  # trailing newline
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers for write_review_markdown
# ---------------------------------------------------------------------------

def _behaviours_applied(case: CaseSpec) -> str:
    """Comma-joined list of unique behaviour values from supplier_lines."""
    seen: list[str] = []
    for sl in case.supplier_lines:
        val = sl.behaviour.value
        if val not in seen:
            seen.append(val)
    return ", ".join(seen) if seen else "—"


def _quote_excerpt(case: CaseSpec) -> str:
    """One-liner: first supplier line's part number + behaviour.

    Uses the first non-missing supplier line when possible so the excerpt
    refers to something that actually appears in the rendered quote.
    """
    for sl in case.supplier_lines:
        return f"{sl.quoted_part_number} ({sl.behaviour.value})"
    # Fallback: no supplier lines at all (should not happen in practice)
    if case.bom_lines:
        return f"{case.bom_lines[0].part_number} (no supplier lines)"
    return "—"
