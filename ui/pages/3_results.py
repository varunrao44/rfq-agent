from __future__ import annotations
import sys
import streamlit as st
from pathlib import Path

from ui.components.data_loading import (
    load_results,
    load_summary,
    summary_is_stale,
)
_REPO_ROOT = Path(__file__).parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ui.components.metrics_charts import (
    all_runs_table,
    model_comparison_table,
    accuracy_by_tier_chart,
    failure_type_chart,
    failed_cases_drilldown,
)

st.set_page_config(page_title="Results — RFQ Agent", layout="wide")
st.title("Evaluation Results")

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).parents[2]
_SUMMARY_PATH = _ROOT / "outputs" / "summary.json"
_RESULTS_PATH = _ROOT / "outputs" / "results.jsonl"


summary = load_summary(_SUMMARY_PATH)

if summary is None:
    st.warning("Run the eval runner to generate results.")
    st.stop()

results = load_results(_RESULTS_PATH)
stale_summary = summary_is_stale(summary, _RESULTS_PATH)

if stale_summary:
    st.warning(
        "Aggregate summary is stale because results.jsonl has been updated "
        "since summary.json was generated. Aggregate metrics are hidden."
    )

# ---------------------------------------------------------------------------
# Model comparison table
# ---------------------------------------------------------------------------

if not stale_summary:
    st.subheader("Model Comparison")
    try:
        model_comparison_table(summary)
    except Exception as exc:
        st.info(f"Model comparison table unavailable: {exc}")

# ---------------------------------------------------------------------------
# Tabbed drill-downs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    ["All Runs", "Accuracy by Tier", "Failure Types", "Failed Cases"]
)

with tab1:
    try:
        all_runs_table(results)
    except Exception as exc:
        st.info(f"All runs table unavailable: {exc}")

with tab2:
    if stale_summary:
        st.info("Accuracy by tier is unavailable until summary.json is refreshed.")
    else:
        try:
            accuracy_by_tier_chart(summary)
        except Exception as exc:
            st.info(f"Accuracy by tier chart unavailable: {exc}")

with tab3:
    if stale_summary:
        st.info("Failure type summary is unavailable until summary.json is refreshed.")
    else:
        try:
            failure_type_chart(summary)
        except Exception as exc:
            st.info(f"Failure type chart unavailable: {exc}")

with tab4:
    try:
        failed_cases_drilldown(results)
    except Exception as exc:
        st.info(f"Failed cases drill-down unavailable: {exc}")
