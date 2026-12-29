"""Streamlit + Altair chart components for the Results page.

Each function accepts the parsed ``summary.json`` dict or a list of
``results.jsonl`` records and renders directly into the Streamlit app.
All functions handle empty / None inputs gracefully.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st


def _percentage_value(value: float | None) -> float | None:
    """Convert a stored 0..1 fraction to a percentage for display."""
    if value is None:
        return None
    return float(value) * 100.0


# ---------------------------------------------------------------------------
# Model comparison table
# ---------------------------------------------------------------------------


def model_comparison_table(summary: dict | None) -> None:
    """Display a ``st.dataframe`` comparing models on accuracy and cost.

    Columns: Model, Gold Accuracy, Synthetic Accuracy, Cost/100 Quotes.

    Args:
        summary: Parsed ``outputs/summary.json`` dict, or ``None``.
    """
    if not summary or not summary.get("models"):
        st.info("No data available yet.")
        return

    rows: list[dict] = []
    for model_name, model_data in summary["models"].items():
        gold_accuracy = None
        synthetic_accuracy = None
        cost_per_100 = None

        gold = model_data.get("gold") or {}
        synthetic = model_data.get("synthetic") or {}
        overall = synthetic.get("overall") or {}

        gold_accuracy = gold.get("line_match_accuracy")
        synthetic_accuracy = overall.get("line_match_accuracy")
        cost_per_100 = gold.get("cost_per_100_quotes_usd")

        rows.append(
            {
                "Model": model_name,
                "Gold Accuracy": _percentage_value(gold_accuracy),
                "Synthetic Accuracy": _percentage_value(synthetic_accuracy),
                "Cost / 100 Quotes (USD)": cost_per_100,
            }
        )

    if not rows:
        st.info("No data available yet.")
        return

    df = pd.DataFrame(rows)
    df["_sort"] = df["Gold Accuracy"].fillna(-1)
    df = df.sort_values("_sort", ascending=False).drop(columns="_sort")
    st.dataframe(
        df,
        use_container_width=True,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "Gold Accuracy": st.column_config.NumberColumn(
                "Gold Accuracy",
                format="%.1f%%",
                help="line_match_accuracy on the hand-labelled gold set",
            ),
            "Synthetic Accuracy": st.column_config.NumberColumn(
                "Synthetic Accuracy",
                format="%.1f%%",
                help="line_match_accuracy on the synthetic set (overall)",
            ),
            "Cost / 100 Quotes (USD)": st.column_config.NumberColumn(
                "Cost / 100 Quotes (USD)",
                format="$%.4f",
                help="Estimated API cost for processing 100 quotes",
            ),
        },
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# All evaluation runs table
# ---------------------------------------------------------------------------


def _build_run_rows(results: list[dict]) -> list[dict]:
    """Build display rows for every evaluation trial record."""
    rows: list[dict] = []
    for record in sorted(
        results,
        key=lambda r: (
            str(r.get("case_id", "")),
            str(r.get("model", "")),
            int(r.get("trial", 0) or 0),
        ),
    ):
        rows.append(
            {
                "Case": record.get("case_id"),
                "Model": record.get("model"),
                "Trial": record.get("trial"),
                "Set": record.get("set_type"),
                "Tier": record.get("tier"),
                "Line Match Accuracy": _percentage_value(
                    record.get("line_match_accuracy")
                ),
                "Price Extraction Accuracy": _percentage_value(
                    record.get("price_extraction_accuracy")
                ),
                "Flag Precision": _percentage_value(record.get("flag_precision")),
                "Flag Recall": _percentage_value(record.get("flag_recall")),
                "Failure Labels": ", ".join(record.get("failure_labels") or []),
                "Latency (ms)": record.get("latency_ms"),
                "Input Tokens": record.get("input_tokens"),
                "Output Tokens": record.get("output_tokens"),
                "Estimated Cost (USD)": record.get("estimated_cost_usd"),
                "All Trials Correct": record.get("all_trials_correct"),
            }
        )
    return rows


def all_runs_table(results: list[dict] | None) -> None:
    """Display every evaluation trial from ``outputs/results.jsonl``."""
    if not results:
        st.info("No evaluation run data available yet.")
        return

    df = pd.DataFrame(_build_run_rows(results))
    st.dataframe(
        df,
        use_container_width=True,
        column_config={
            "Line Match Accuracy": st.column_config.NumberColumn(
                "Line Match Accuracy",
                format="%.1f%%",
            ),
            "Price Extraction Accuracy": st.column_config.NumberColumn(
                "Price Extraction Accuracy",
                format="%.1f%%",
            ),
            "Flag Precision": st.column_config.NumberColumn(
                "Flag Precision",
                format="%.1f%%",
            ),
            "Flag Recall": st.column_config.NumberColumn(
                "Flag Recall",
                format="%.1f%%",
            ),
            "Estimated Cost (USD)": st.column_config.NumberColumn(
                "Estimated Cost (USD)",
                format="$%.6f",
            ),
        },
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Accuracy by tier chart
# ---------------------------------------------------------------------------


def accuracy_by_tier_chart(summary: dict | None) -> None:
    """Display an Altair bar chart of ``line_match_accuracy`` by tier per model.

    X axis: tier (easy / medium / hard).
    Y axis: line_match_accuracy.
    Color: model.

    Args:
        summary: Parsed ``outputs/summary.json`` dict, or ``None``.
    """
    if not summary or not summary.get("models"):
        st.info("No data available yet.")
        return

    rows: list[dict] = []
    tiers = ["easy", "medium", "hard"]

    for model_name, model_data in summary["models"].items():
        synthetic = model_data.get("synthetic") or {}
        by_tier = synthetic.get("by_tier") or {}
        for tier in tiers:
            tier_data = by_tier.get(tier) or {}
            accuracy = tier_data.get("line_match_accuracy")
            if accuracy is not None:
                rows.append(
                    {
                        "Model": model_name,
                        "Tier": tier.capitalize(),
                        "Line Match Accuracy": accuracy,
                    }
                )

    if not rows:
        st.info("No tier accuracy data available yet.")
        return

    df = pd.DataFrame(rows)

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X(
                "Tier:N",
                sort=["Easy", "Medium", "Hard"],
                axis=alt.Axis(title="Difficulty Tier"),
            ),
            y=alt.Y(
                "Line Match Accuracy:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(title="Line Match Accuracy", format=".0%"),
            ),
            color=alt.Color("Model:N", legend=alt.Legend(title="Model")),
            xOffset=alt.XOffset("Model:N"),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Tier:N"),
                alt.Tooltip("Line Match Accuracy:Q", format=".2%"),
            ],
        )
        .properties(
            title="Line Match Accuracy by Difficulty Tier",
            height=350,
        )
    )

    st.altair_chart(chart, use_container_width=True)


# ---------------------------------------------------------------------------
# Failure type chart
# ---------------------------------------------------------------------------


def failure_type_chart(summary: dict | None) -> None:
    """Display an Altair grouped bar chart of failure label counts per model.

    X axis: failure_label.
    Y axis: count.
    Color: model.

    Args:
        summary: Parsed ``outputs/summary.json`` dict, or ``None``.
    """
    if not summary or not summary.get("models"):
        st.info("No data available yet.")
        return

    failure_labels = [
        "wrong_match",
        "missed_line",
        "hallucinated_line",
        "wrong_price",
        "unit_error",
        "currency_error",
        "missed_flag",
        "false_flag",
    ]

    rows: list[dict] = []
    for model_name, model_data in summary["models"].items():
        failure_counts = model_data.get("failure_counts") or {}
        for label in failure_labels:
            count = failure_counts.get(label, 0)
            rows.append(
                {
                    "Model": model_name,
                    "Failure Type": label,
                    "Count": count,
                }
            )

    if not rows:
        st.info("No failure data available yet.")
        return

    df = pd.DataFrame(rows)

    # Only show labels that have at least one non-zero count across all models
    nonzero_labels = df.groupby("Failure Type")["Count"].sum()
    nonzero_labels = nonzero_labels[nonzero_labels > 0].index.tolist()
    if not nonzero_labels:
        st.info("No failures recorded yet — all counts are zero.")
        return

    df = df[df["Failure Type"].isin(nonzero_labels)]

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X(
                "Failure Type:N",
                axis=alt.Axis(title="Failure Type", labelAngle=-30),
            ),
            y=alt.Y(
                "Count:Q",
                axis=alt.Axis(title="Count", tickMinStep=1),
            ),
            color=alt.Color("Model:N", legend=alt.Legend(title="Model")),
            xOffset=alt.XOffset("Model:N"),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Failure Type:N"),
                alt.Tooltip("Count:Q"),
            ],
        )
        .properties(
            title="Failure Type Breakdown by Model",
            height=350,
        )
    )

    st.altair_chart(chart, use_container_width=True)


# ---------------------------------------------------------------------------
# Failed cases drill-down
# ---------------------------------------------------------------------------


def failed_cases_drilldown(results: list[dict] | None) -> None:
    """Display an ``st.expander`` per failed case showing expected vs actual.

    A case is considered failed when ``line_match_accuracy < 1.0``.
    Cases are grouped by ``case_id``; each expander shows the first trial
    record's expected vs actual information.

    Args:
        results: List of parsed ``outputs/results.jsonl`` records, or ``None``.
    """
    if not results:
        st.info("No results data available yet.")
        return

    # Filter to failed trials
    failed = [r for r in results if _is_failed(r)]

    if not failed:
        st.success("No failed cases found — all trials achieved perfect accuracy.")
        return

    # Group by case_id; keep one representative record per (case_id, model)
    grouped: dict[str, list[dict]] = {}
    for record in failed:
        case_id = record.get("case_id", "unknown")
        grouped.setdefault(case_id, []).append(record)

    st.write(f"**{len(grouped)} case(s) with failures:**")

    for case_id in sorted(grouped.keys()):
        records = grouped[case_id]
        # Summarise across models in this case
        models_affected = sorted({r.get("model", "unknown") for r in records})
        worst_accuracy = min(
            (r.get("line_match_accuracy", 0.0) or 0.0) for r in records
        )
        failure_labels: list[str] = []
        for r in records:
            failure_labels.extend(r.get("failure_labels") or [])
        unique_labels = sorted(set(failure_labels))

        label = (
            f"🔴 {case_id} — accuracy {worst_accuracy:.0%} "
            f"| models: {', '.join(models_affected)} "
            f"| failures: {', '.join(unique_labels) if unique_labels else 'none recorded'}"
        )

        with st.expander(label, expanded=False):
            # Per-model breakdown
            for model_name in models_affected:
                model_records = [r for r in records if r.get("model") == model_name]
                st.markdown(f"**Model: `{model_name}`**")

                col_expected, col_actual = st.columns(2)

                with col_expected:
                    st.markdown("**Expected**")
                    expected_matches = _collect_field(
                        model_records, "expected_matches"
                    )
                    expected_flags = _collect_field(
                        model_records, "expected_flags"
                    )
                    if expected_matches is not None:
                        st.json(expected_matches, expanded=False)
                    else:
                        st.caption("expected_matches not recorded")
                    if expected_flags is not None:
                        st.json(expected_flags, expanded=False)
                    else:
                        st.caption("expected_flags not recorded")

                with col_actual:
                    st.markdown("**Actual**")
                    predicted_matches = _collect_field(
                        model_records, "predicted_matches"
                    )
                    predicted_flags = _collect_field(
                        model_records, "predicted_flags"
                    )
                    if predicted_matches is not None:
                        st.json(predicted_matches, expanded=False)
                    else:
                        st.caption("predicted_matches not recorded")
                    if predicted_flags is not None:
                        st.json(predicted_flags, expanded=False)
                    else:
                        st.caption("predicted_flags not recorded")

                # Failure labels for this model
                model_labels = sorted(
                    {lbl for r in model_records for lbl in (r.get("failure_labels") or [])}
                )
                if model_labels:
                    st.markdown(
                        "**Failure labels:** "
                        + ", ".join(f"`{lbl}`" for lbl in model_labels)
                    )

                # Per-trial accuracy
                trial_rows = [
                    {
                        "Trial": r.get("trial", "?"),
                        "Accuracy": r.get("line_match_accuracy"),
                        "Flag Precision": r.get("flag_precision"),
                        "Flag Recall": r.get("flag_recall"),
                        "Latency (ms)": r.get("latency_ms"),
                    }
                    for r in sorted(model_records, key=lambda x: x.get("trial", 0))
                ]
                if trial_rows:
                    st.dataframe(
                        pd.DataFrame(trial_rows),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.divider()


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _is_failed(record: dict) -> bool:
    """Return True when this trial has any failure or imperfect accuracy."""
    if record.get("failure_labels"):
        return True
    accuracy = record.get("line_match_accuracy")
    if accuracy is None:
        return False
    return float(accuracy) < 1.0


def _collect_field(records: list[dict], field: str):
    """Return the first non-None value for *field* across *records*, or None."""
    for r in records:
        value = r.get(field)
        if value is not None:
            return value
    return None
