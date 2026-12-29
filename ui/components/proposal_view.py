"""Streamlit component for rendering a Proposal as widgets."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st


# FlagType values that indicate high severity (use st.error instead of st.warning)
_HIGH_SEVERITY_TYPES = {"MISSING_LINE", "missing"}

_FLAG_LABELS = {
    "LEAD_TIME_TOO_LONG": "Lead time too long",
    "MISSING_LINE": "Missing line",
    "MOQ_ABOVE_NEED": "MOQ above need",
    "PRICE_UNCLEAR": "Price unclear",
    "SUBSTITUTE_PART": "Substitute part",
}


def _flag_type_text(value: object) -> str:
    """Convert a string or enum flag type to a readable label."""
    raw = getattr(value, "value", value)
    text = str(raw).upper()
    return _FLAG_LABELS.get(text, text.replace("_", " ").title())


def _flag_rows(raw_flags: list[dict]) -> list[dict]:
    """Build reviewer-friendly rows for proposal flags."""
    rows: list[dict] = []
    for flag in raw_flags:
        flag_type = flag.get("type", "")
        type_text = _flag_type_text(flag_type)
        part = flag.get("bom_part_number") or flag.get("part_number", "")
        message = flag.get("message") or part or "No details."
        raw_type = getattr(flag_type, "value", flag_type)
        raw_type_text = str(raw_type).upper()
        severity = (
            "High"
            if raw_type_text in _HIGH_SEVERITY_TYPES
            or "missing" in raw_type_text.lower()
            else "Review"
        )
        rows.append(
            {
                "Severity": severity,
                "Issue": type_text,
                "BOM Part #": part,
                "Details": message,
            }
        )
    return rows


def _flag_counts(raw_flags: list[dict]) -> list[dict]:
    """Build a concise issue-type breakdown for reviewers."""
    counts = Counter(_flag_type_text(flag.get("type", "")) for flag in raw_flags)
    return [
        {"Issue": issue, "Count": count}
        for issue, count in sorted(counts.items())
    ]


def _colour_confidence_row(row: pd.Series) -> list[str]:
    """Return per-cell CSS background colour for a DataFrame row based on confidence."""
    conf = row.get("confidence", 1.0)
    if conf is None:
        colour = ""
    elif conf < 0.5:
        colour = "background-color: #ffcccc"  # red
    elif conf < 0.7:
        colour = "background-color: #fff3cd"  # amber
    else:
        colour = ""
    return [colour] * len(row)


def render_proposal(
    proposal_dict: dict | None,
    *,
    case_id: str | None = None,
    source: str | None = None,
    model: str | None = None,
    mode: str | None = None,
    timestamp: str | None = None,
) -> None:
    """Render a Proposal as Streamlit widgets.

    Parameters
    ----------
    proposal_dict:
        A dict matching the Proposal schema::

            {
                "summary": str,
                "matches": [
                    {
                        "bom_part_number": str,   # from bom_line.part_number
                        "quoted_part_number": str, # from quote_line.part_number
                        "confidence": float,
                        "unit_price": float | None,
                        "currency": str,
                        "is_substitute": bool,
                        "lead_time_days": int | None,
                        "moq": int | None,
                    },
                    ...
                ],
                "flags": [
                    {
                        "type": str,
                        "bom_part_number": str,
                        "message": str,
                    },
                    ...
                ],
            }

        The function also accepts dicts produced directly from ``Proposal.model_dump()``,
        where each match is a nested dict with ``bom_line`` and ``quote_line`` sub-dicts.
    """
    if not proposal_dict:
        st.info("No proposal to display.")
        return

    context_parts = []
    if case_id:
        context_parts.append(f"Case: `{case_id}`")
    if source:
        context_parts.append(f"Source: {source}")
    if model:
        context_parts.append(f"Model: `{model}`")
    if mode:
        context_parts.append(f"Run: {mode}")
    if timestamp:
        context_parts.append(f"Time: {timestamp}")
    if context_parts:
        st.markdown(" · ".join(context_parts))

    # ------------------------------------------------------------------ summary
    summary = proposal_dict.get("summary", "")
    raw_matches = proposal_dict.get("matches", [])
    raw_flags = proposal_dict.get("flags", [])

    match_count = len(raw_matches)
    flag_count = len(raw_flags)
    missing_count = sum(
        1
        for flag in raw_flags
        if "missing" in str(getattr(flag.get("type"), "value", flag.get("type"))).lower()
    )

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Matched Lines", match_count)
    metric_col2.metric("Issues to Review", flag_count)
    metric_col3.metric("Missing Lines", missing_count)

    if summary:
        st.markdown(
            f'<div class="status-card" style="margin:8px 0 14px"><strong>Proposal summary</strong>'
            f'<span>{summary}</span></div>',
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------ matches
    if raw_matches:
        st.subheader("Matches")

        rows: list[dict] = []
        for m in raw_matches:
            # Support both flattened dicts (from results.jsonl) and nested
            # Pydantic model_dump() output.
            if "bom_line" in m and isinstance(m["bom_line"], dict):
                bom_line = m["bom_line"] or {}
                quote_line = m.get("quote_line") or {}
                row = {
                    "bom_part_number": bom_line.get("part_number", ""),
                    "quoted_part_number": quote_line.get("part_number", ""),
                    "confidence": m.get("confidence"),
                    "unit_price": quote_line.get("unit_price"),
                    "currency": quote_line.get("currency", "USD"),
                    "is_substitute": quote_line.get("is_substitute", False),
                    "lead_time_days": quote_line.get("lead_time_days"),
                    "moq": quote_line.get("moq"),
                    "reason": m.get("reason", ""),
                }
            else:
                # Flattened format (pre-serialised proposal_dict from the UI layer).
                row = {
                    "bom_part_number": m.get("bom_part_number", ""),
                    "quoted_part_number": m.get("quoted_part_number", ""),
                    "confidence": m.get("confidence"),
                    "unit_price": m.get("unit_price"),
                    "currency": m.get("currency", "USD"),
                    "is_substitute": m.get("is_substitute", False),
                    "lead_time_days": m.get("lead_time_days"),
                    "moq": m.get("moq"),
                    "reason": m.get("reason", ""),
                }
            rows.append(row)

        df = pd.DataFrame(rows)

        # Apply row-level colour coding based on confidence.
        styled = df.style.apply(_colour_confidence_row, axis=1)

        st.dataframe(
            styled,
            use_container_width=True,
            column_config={
                "confidence": st.column_config.NumberColumn(
                    "Confidence",
                    format="%.2f",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "unit_price": st.column_config.NumberColumn(
                    "Unit Price",
                    format="%.4f",
                ),
                "bom_part_number": st.column_config.TextColumn("BOM Part #"),
                "quoted_part_number": st.column_config.TextColumn("Quoted Part #"),
                "currency": st.column_config.TextColumn("Currency"),
                "is_substitute": st.column_config.CheckboxColumn("Substitute?"),
                "lead_time_days": st.column_config.NumberColumn("Lead Time (days)"),
                "moq": st.column_config.NumberColumn("MOQ"),
                "reason": st.column_config.TextColumn("Reason"),
            },
        )
    else:
        st.write("No matches found.")

    # ------------------------------------------------------------------ flags
    if raw_flags:
        st.subheader("Issue breakdown")
        st.dataframe(
            pd.DataFrame(_flag_counts(raw_flags)),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Issue": st.column_config.TextColumn("Issue"),
                "Count": st.column_config.NumberColumn("Count"),
            },
        )
        st.subheader("Flags")
        flag_df = pd.DataFrame(_flag_rows(raw_flags))
        st.dataframe(
            flag_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Severity": st.column_config.TextColumn("Severity"),
                "Issue": st.column_config.TextColumn("Issue"),
                "BOM Part #": st.column_config.TextColumn("BOM Part #"),
                "Details": st.column_config.TextColumn("Details"),
            },
        )
