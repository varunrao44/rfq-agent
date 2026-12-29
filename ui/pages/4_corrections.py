from __future__ import annotations
import streamlit as st
import json
import os
import shutil
from pathlib import Path
from datetime import datetime

st.set_page_config(page_title="Corrections — RFQ Agent", layout="wide")
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Human feedback</div>
      <h1>Close the loop from review to eval.</h1>
      <p>Approvals and rejections are preserved as an append-only correction trail.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

_WORKSPACE = Path(__file__).parents[2]
_DECISIONS_PATH = _WORKSPACE / "outputs" / "decisions.jsonl"
_CASES_DIR = _WORKSPACE / "data" / "cases"
_SYNTHETIC_DIR = _WORKSPACE / "data" / "synthetic"


def _load_decisions() -> list[dict]:
    if not _DECISIONS_PATH.exists():
        return []
    return [
        json.loads(line)
        for line in _DECISIONS_PATH.read_text().splitlines()
        if line.strip()
    ]


def _next_export_id() -> str:
    """Return the next available case_exported_NNN id."""
    existing = {p.name for p in _CASES_DIR.iterdir() if p.is_dir()} if _CASES_DIR.exists() else set()
    n = 1
    while True:
        candidate = f"case_exported_{n:03d}"
        if candidate not in existing:
            return candidate
        n += 1


def _case_id_from_record(record: dict) -> str | None:
    """
    Extract a case_id from a decision record.

    The decisions.jsonl schema written by the CLI and Try It page stores
    ``bom_path`` and ``quote_path`` rather than a bare ``case_id``.  We
    derive the id by looking for a matching directory under data/cases or
    data/synthetic.  If the record already has a ``case_id`` key we use it
    directly.
    """
    if record.get("case_id"):
        return record["case_id"]

    # Try to infer from quote_path: e.g. "data/quotes/case1.txt" → "case1"
    quote_path = record.get("quote_path", "")
    if quote_path:
        stem = Path(quote_path).stem  # "case1"
        # Check data/cases/<stem>
        if (_CASES_DIR / stem).exists():
            return stem
        # Check data/synthetic/<stem>
        if (_SYNTHETIC_DIR / stem).exists():
            return stem

    return None


def _find_source_dir(case_id: str) -> Path | None:
    """Return the source case directory, checking cases/ then synthetic/."""
    if case_id is None:
        return None
    for base in (_CASES_DIR, _SYNTHETIC_DIR):
        candidate = base / case_id
        if candidate.is_dir():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Load and display decisions
# ---------------------------------------------------------------------------

decisions = _load_decisions()

if not decisions:
    k1, k2 = st.columns(2)
    k1.metric("Approved", 0)
    k2.metric("Rejected", 0)
    st.info("No decisions recorded yet. Use the Try It page to approve or reject a replay or live result.")

# Build a display-friendly list
rows = []
for rec in decisions:
    rows.append(
        {
            "case_id": _case_id_from_record(rec) or "—",
            "decision": rec.get("decision", "—"),
            "timestamp": rec.get("timestamp", "—"),
            "model": rec.get("model", "—"),
        }
    )

try:
    import pandas as pd

    df = pd.DataFrame(rows)

    # Colour-code approved/rejected rows
    def _colour_row(row):
        if row["decision"] == "approved":
            return ["background-color: #d4edda"] * len(row)
        elif row["decision"] == "rejected":
            return ["background-color: #f8d7da"] * len(row)
        return [""] * len(row)

    styled = df.style.apply(_colour_row, axis=1)
    st.dataframe(styled, use_container_width=True)

except ImportError:
    # Fallback if pandas is somehow unavailable
    st.dataframe(rows, use_container_width=True)

# Summary counts
approved_count = sum(1 for r in rows if r["decision"] == "approved")
rejected_count = sum(1 for r in rows if r["decision"] == "rejected")
st.caption(f"**{approved_count} approved, {rejected_count} rejected**")

# ---------------------------------------------------------------------------
# DEV_MODE export section
# ---------------------------------------------------------------------------

try:
    dev_mode = str(st.secrets.get("DEV_MODE", os.environ.get("DEV_MODE", "false"))).lower() == "true"
except Exception:
    dev_mode = os.environ.get("DEV_MODE", "false").lower() == "true"

if dev_mode:
    st.divider()
    st.info("🛠️ Developer Mode Active")

    rejected_records = [
        (rec, _case_id_from_record(rec))
        for rec in decisions
        if rec.get("decision") == "rejected"
    ]

    if not rejected_records:
        st.write("No rejected decisions to export.")
    else:
        st.subheader("Export Rejected Cases")
        for rec, case_id in rejected_records:
            label = case_id or "unknown"
            ts = rec.get("timestamp", "")
            with st.expander(f"Rejected: {label}  ({ts})"):
                if case_id is None:
                    st.warning(
                        "Could not determine a case_id for this record — "
                        "no source directory to copy."
                    )
                    continue

                source_dir = _find_source_dir(case_id)

                if source_dir is None:
                    st.warning(
                        f"Source directory for case `{case_id}` not found in "
                        "`data/cases/` or `data/synthetic/`."
                    )
                    continue

                st.write(f"**Source:** `{source_dir.relative_to(_WORKSPACE)}`")

                button_key = f"export_{case_id}_{ts}"
                if st.button("📁 Export as eval case", key=button_key):
                    new_case_id = _next_export_id()
                    dest_dir = _CASES_DIR / new_case_id
                    try:
                        shutil.copytree(str(source_dir), str(dest_dir))
                        st.success(
                            f"Exported to `data/cases/{new_case_id}/` ✓"
                        )
                    except Exception as exc:  # pragma: no cover
                        st.error(f"Export failed: {exc}")
