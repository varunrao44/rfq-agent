import streamlit as st
from pathlib import Path

from ui.components.data_loading import load_summary, summary_is_stale

st.set_page_config(page_title="Overview — RFQ Agent", layout="wide")
st.title("RFQ Agent — Overview")

# --- Description ---
st.markdown(
    """
    RFQ Agent is an AI-powered tool that automates the extraction and analysis of supplier
    quotations against a Bill of Materials (BOM). Given a BOM CSV and a supplier's quote
    document, the agent identifies matching parts, flags pricing anomalies, delivery issues,
    and substitutions, then assembles a structured proposal for buyer review.
    """
)

# --- Architecture Diagram ---
st.subheader("Architecture")
st.graphviz_chart("""
digraph rfq_agent {
    graph [rankdir=LR, bgcolor="#0e1117", pad="0.4", nodesep="0.5", ranksep="0.8"]
    node  [shape=box, style="filled,rounded", fontname="Helvetica", fontsize=11,
           fontcolor="#cdd9e5", color="#444", penwidth=1.2]
    edge  [color="#888", arrowsize=0.8]

    subgraph cluster_datagen {
        label="data_gen"
        fontcolor="#4a9eff"
        color="#4a9eff"
        fontsize=12
        style=rounded

        parts_pool  [label="parts_pool.py\\n150 electronics parts", fillcolor="#1e2a3a"]
        spec_builder [label="spec_builder.py\\nbehaviours → CaseSpec",  fillcolor="#1e2a3a"]
        renderer    [label="renderer.py\\nspec → quote.txt",             fillcolor="#1e2a3a"]
        main_gen    [label="__main__.py\\nCLI: generate 60 cases",       fillcolor="#1e2a3a"]

        parts_pool -> spec_builder -> renderer -> main_gen
    }

    subgraph cluster_core {
        label="rfq_agent (core)"
        fontcolor="#f0a500"
        color="#f0a500"
        fontsize=12
        style=rounded

        extract  [label="extract_quote\\nLLM → QuoteLines", fillcolor="#2a1f10"]
        match    [label="match_to_bom\\nexact + LLM fallback", fillcolor="#2a1f10"]
        flag     [label="flag_issues\\ndeterministic rules",    fillcolor="#2a1f10"]

        extract -> match -> flag
    }

    subgraph cluster_eval {
        label="eval_runner.py"
        fontcolor="#7ee787"
        color="#7ee787"
        fontsize=12
        style=rounded

        runner    [label="case × model × trial loop", fillcolor="#1f3a2a"]
        cache     [label="SHA-256 response cache",    fillcolor="#1f3a2a"]
        classifier [label="failure_classifier.py",   fillcolor="#1f3a2a"]
        results   [label="results.jsonl\\nsummary.json", fillcolor="#1f3a2a"]

        runner -> cache
        runner -> classifier
        runner -> results
    }

    subgraph cluster_ui {
        label="Streamlit UI"
        fontcolor="#bc8cff"
        color="#bc8cff"
        fontsize=12
        style=rounded

        overview    [label="1_overview.py",         fillcolor="#2a1f3a"]
        try_it      [label="2_try_it.py\\nreplay / live", fillcolor="#2a1f3a"]
        results_pg  [label="3_results.py",          fillcolor="#2a1f3a"]
        corrections [label="4_corrections.py",      fillcolor="#2a1f3a"]
    }

    main_gen  -> runner   [label="synthetic cases"]
    runner    -> extract  [style=dashed]
    flag      -> results  [style=dashed]
    results   -> overview
    results   -> results_pg
    extract   -> try_it   [label="live mode" style=dashed]
}
""")

# --- Headline Numbers ---
st.subheader("Key Metrics")

SUMMARY_PATH = Path(__file__).parents[2] / "outputs" / "summary.json"
RESULTS_PATH = Path(__file__).parents[2] / "outputs" / "results.jsonl"

try:
    summary = load_summary(SUMMARY_PATH)

    stale_summary = summary is not None and summary_is_stale(
        summary, RESULTS_PATH
    )

    if summary is not None and not stale_summary:
        primary_model = summary.get("primary_model") or next(iter(summary.get("models", {})), None)

        if primary_model and primary_model in summary.get("models", {}):
            model_data = summary["models"][primary_model]

            gold_accuracy = model_data.get("gold", {}).get("line_match_accuracy")
            synthetic_accuracy = (
                model_data.get("synthetic", {})
                .get("overall", {})
                .get("line_match_accuracy")
            )
            cost_per_100 = model_data.get("gold", {}).get("cost_per_100_quotes_usd")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Gold Accuracy", f"{gold_accuracy:.1%}" if gold_accuracy is not None else "—")
            with col2:
                st.metric("Synthetic Accuracy", f"{synthetic_accuracy:.1%}" if synthetic_accuracy is not None else "—")
            with col3:
                st.metric("Cost per 100 Quotes", f"${cost_per_100:.4f}" if cost_per_100 is not None else "—")
        elif stale_summary:
            st.warning(
                "Aggregate summary is stale because results.jsonl has been updated "
                "since summary.json was generated."
            )
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Gold Accuracy", "—")
            with col2:
                st.metric("Synthetic Accuracy", "—")
            with col3:
                st.metric("Cost per 100 Quotes", "—")
        else:
            st.info("Results not yet available. Run the eval runner to generate summary.json.")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Gold Accuracy", "—")
            with col2:
                st.metric("Synthetic Accuracy", "—")
            with col3:
                st.metric("Cost per 100 Quotes", "—")
    else:
        st.info("Results not yet available. Run the eval runner to generate summary.json.")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Gold Accuracy", "—")
        with col2:
            st.metric("Synthetic Accuracy", "—")
        with col3:
            st.metric("Cost per 100 Quotes", "—")

except Exception:
    st.warning("Could not load metrics from outputs/summary.json.")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Gold Accuracy", "—")
    with col2:
        st.metric("Synthetic Accuracy", "—")
    with col3:
        st.metric("Cost per 100 Quotes", "—")
