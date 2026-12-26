"""Evaluation harness for rfq-agent: runs labelled cases and computes accuracy metrics."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from rfq_agent.config import CASES_DIR, EVAL_RESULTS_PATH
from rfq_agent.state import GraphState
from rfq_agent.loaders import load_bom
from rfq_agent.models import BomLine
from rfq_agent.nodes.extract_quote import extract_quote
from rfq_agent.nodes.flag_issues import flag_issues
from rfq_agent.nodes.match_to_bom import match_to_bom

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _compute_line_match_accuracy(
    matches: list[dict],
    proposal_matches: list,
) -> float | None:
    """Compute fraction of expected matches where predicted bom_part_number is correct.

    Args:
        matches: Expected match dicts from expected.json (list of objects with
            ``quote_part_number`` and ``bom_part_number``).
        proposal_matches: Match objects produced by the pipeline.

    Returns:
        Accuracy as a float in [0.0, 1.0], or None when ``matches`` is empty.
    """
    if not matches:
        return None

    # Build a lookup: quote_part_number (uppercased) -> predicted bom_part_number
    predicted: dict[str, str | None] = {}
    for m in proposal_matches:
        qpn = m.quote_line.part_number
        bpn = m.bom_line.part_number if m.bom_line is not None else None
        if qpn is not None:
            predicted[qpn.upper()] = bpn.upper() if bpn else None

    correct = 0
    for exp in matches:
        exp_qpn: str = exp["quote_part_number"].upper()
        exp_bpn: str = exp["bom_part_number"].upper()
        pred_bpn = predicted.get(exp_qpn)
        if pred_bpn is not None and pred_bpn == exp_bpn:
            correct += 1

    return correct / len(matches)


def _compute_price_extraction_accuracy(
    expected_matches: list[dict],
    proposal_matches: list,
) -> float | None:
    """Compute fraction of quote lines where price presence matches expected.

    Only considered when at least one expected match entry has a ``price_present``
    boolean field.

    Args:
        expected_matches: Expected match dicts from expected.json.
        proposal_matches: Match objects from the pipeline.

    Returns:
        Accuracy float in [0.0, 1.0], or None if no expected entry has
        ``price_present``.
    """
    # Keep only entries that declare price_present
    price_entries = [e for e in expected_matches if "price_present" in e]
    if not price_entries:
        return None

    # Build a lookup: quote_part_number (uppercased) -> unit_price (may be None)
    predicted: dict[str, float | None] = {}
    for m in proposal_matches:
        qpn = m.quote_line.part_number
        if qpn is not None:
            predicted[qpn.upper()] = m.quote_line.unit_price

    correct = 0
    for exp in price_entries:
        qpn: str = exp["quote_part_number"].upper()
        expected_has_price: bool = bool(exp["price_present"])
        predicted_price = predicted.get(qpn)
        predicted_has_price = predicted_price is not None
        if predicted_has_price == expected_has_price:
            correct += 1

    return correct / len(price_entries)


def _compute_flag_metrics(
    expected_flags: list[dict],
    proposal_flags: list,
) -> tuple[float | None, float | None]:
    """Compute flag precision and recall.

    Flags are compared as (type, bom_part_number) tuples (both uppercased).

    Args:
        expected_flags: List of dicts with ``type`` and ``bom_part_number`` keys.
        proposal_flags: Flag objects from the pipeline.

    Returns:
        (precision, recall) tuple. Each element is a float in [0.0, 1.0] or
        None when the denominator would be zero.
    """
    expected_set: set[tuple[str, str]] = {
        (e["type"].upper(), e["bom_part_number"].upper()) for e in expected_flags
    }
    predicted_set: set[tuple[str, str]] = {
        (f.type.value.upper(), f.bom_part_number.upper()) for f in proposal_flags
    }

    intersection = predicted_set & expected_set

    precision: float | None = (
        len(intersection) / len(predicted_set) if predicted_set else None
    )
    recall: float | None = (
        len(intersection) / len(expected_set) if expected_set else None
    )

    return precision, recall


# ---------------------------------------------------------------------------
# Case runner
# ---------------------------------------------------------------------------


def run_case(case_dir: Path, bom_lines: list[BomLine]) -> dict:
    """Run the pipeline against one labelled case and return a metrics dict.

    Calls ``extract_quote`` → ``match_to_bom`` → ``flag_issues`` directly
    (without the LangGraph compiled graph) to skip the human-approval interrupt.

    Args:
        case_dir: Path to a case directory containing ``quote.txt`` and
            ``expected.json``.
        bom_lines: Pre-loaded BOM lines shared across all cases.

    Returns:
        A dict with keys: ``case``, ``line_match_accuracy``,
        ``price_extraction_accuracy``, ``flag_precision``, ``flag_recall``,
        ``timestamp``.
    """
    quote_path = case_dir / "quote.txt"
    expected_path = case_dir / "expected.json"

    quote_text: str = quote_path.read_text(encoding="utf-8")
    with expected_path.open(encoding="utf-8") as fh:
        expected: dict = json.load(fh)

    # Build a minimal GraphState and run the three deterministic/LLM nodes.
    state: GraphState = {
        "bom_lines": bom_lines,
        "quote_text": quote_text,
        "bom_path": "data/bom.csv",
        "quote_path": str(quote_path),
        "quote_lines": [],
        "matches": [],
        "flags": [],
        "proposal": None,
        "decision": None,
        "decision_reason": None,
    }

    state = extract_quote(state)
    state = match_to_bom(state)
    state = flag_issues(state)

    expected_matches: list[dict] = expected.get("matches", [])
    expected_flags_raw: list[dict] = expected.get("flags", [])

    line_match_acc = _compute_line_match_accuracy(expected_matches, state["matches"])
    price_acc = _compute_price_extraction_accuracy(expected_matches, state["matches"])
    flag_prec, flag_recall = _compute_flag_metrics(expected_flags_raw, state["flags"])

    return {
        "case": case_dir.name,
        "line_match_accuracy": line_match_acc,
        "price_extraction_accuracy": price_acc,
        "flag_precision": flag_prec,
        "flag_recall": flag_recall,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
    }


# ---------------------------------------------------------------------------
# Table printer
# ---------------------------------------------------------------------------


def _fmt(value: float | None) -> str:
    """Format a metric value for the summary table.

    Args:
        value: A float in [0.0, 1.0] or None.

    Returns:
        A percentage string like ``"100.0%"`` or ``"N/A"`` for None.
    """
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _print_table(results: list[dict]) -> None:
    """Print a formatted summary table of per-case and aggregate metrics.

    Args:
        results: List of metric dicts returned by :func:`run_case`.
    """
    header = f"{'Case':<10} | {'Line Match':>10} | {'Price Acc':>9} | {'Flag Prec':>9} | {'Flag Recall':>11}"
    separator = "-" * 10 + " | " + "-" * 10 + " | " + "-" * 9 + " | " + "-" * 9 + " | " + "-" * 11

    print(header)
    print(separator)

    for r in results:
        row = (
            f"{r['case']:<10} | "
            f"{_fmt(r['line_match_accuracy']):>10} | "
            f"{_fmt(r['price_extraction_accuracy']):>9} | "
            f"{_fmt(r['flag_precision']):>9} | "
            f"{_fmt(r['flag_recall']):>11}"
        )
        print(row)

    print(separator)

    # --- Aggregate (simple average over non-None values) ---
    def _avg(key: str) -> float | None:
        vals = [r[key] for r in results if r[key] is not None]
        return sum(vals) / len(vals) if vals else None

    agg_row = (
        f"{'Aggregate':<10} | "
        f"{_fmt(_avg('line_match_accuracy')):>10} | "
        f"{_fmt(_avg('price_extraction_accuracy')):>9} | "
        f"{_fmt(_avg('flag_precision')):>9} | "
        f"{_fmt(_avg('flag_recall')):>11}"
    )
    print(agg_row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Iterate over all cases in CASES_DIR, compute metrics, print table, write JSONL.

    Loads ``.env`` for LLM credentials, reads the shared BOM from
    ``data/bom.csv``, then processes each ``data/cases/*/`` sub-directory that
    contains both ``quote.txt`` and ``expected.json``.  Results are appended to
    ``outputs/eval_results.jsonl`` (the directory is created if absent).
    """
    load_dotenv()

    bom_lines = load_bom("data/bom.csv")

    cases_root = Path(CASES_DIR)
    case_dirs = sorted(
        d for d in cases_root.iterdir()
        if d.is_dir()
        and (d / "quote.txt").exists()
        and (d / "expected.json").exists()
    )

    if not case_dirs:
        print(f"No cases found in {cases_root}. Add a case directory with quote.txt and expected.json.")
        return

    results: list[dict] = []
    for case_dir in case_dirs:
        print(f"Running case: {case_dir.name} ...", flush=True)
        metrics = run_case(case_dir, bom_lines)
        results.append(metrics)

    print()
    _print_table(results)

    # Write one JSON record per case to outputs/eval_results.jsonl
    output_path = Path(EVAL_RESULTS_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    print(f"\nResults appended to {EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
