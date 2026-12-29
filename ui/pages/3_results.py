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
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Evaluation cockpit</div>
      <h1>Results that are measurable — and inspectable.</h1>
      <p>Review aggregate accuracy, raw trials, failures and per-tier behavior before trusting a model result.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).parents[2]
_SUMMARY_PATH = _ROOT / "outputs" / "summary.json"
_RESULTS_PATH = _ROOT / "outputs" / "results.jsonl"


summary = load_summary(_SUMMARY_PATH)

if summary is None:
    st.markdown('<span class="pill pill-warn">Waiting for eval artifacts</span>', unsafe_allow_html=True)
    st.info("No results are committed yet. Run the eval suite to populate outputs/results.jsonl and outputs/summary.json.")
    if not results:
        st.stop()

results = load_results(_RESULTS_PATH)
stale_summary = summary_is_stale(summary, _RESULTS_PATH) if summary else False

if stale_summary:
    st.warning(
        "Aggregate summary is stale because results.jsonl has been updated "
        "since summary.json was generated. Aggregate metrics are hidden."
    )

if results:
    gold_count = sum(1 for row in results if row.get("set_type") == "gold")
    synthetic_count = sum(1 for row in results if row.get("set_type") == "synthetic")
    model_count = len({row.get("model") for row in results if row.get("model")})
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Trial records", f"{len(results):,}")
    k2.metric("Models", model_count)
    k3.metric("Gold trials", f"{gold_count:,}")
    k4.metric("Synthetic trials", f"{synthetic_count:,}")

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
