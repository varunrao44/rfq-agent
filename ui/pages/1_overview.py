from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui.components.data_loading import load_results, load_summary, summary_is_stale

st.set_page_config(page_title="Overview - RFQ Agent", layout="wide")

ROOT = Path(__file__).parents[2]
SUMMARY_PATH = ROOT / "outputs" / "summary.json"
RESULTS_PATH = ROOT / "outputs" / "results.jsonl"

summary = load_summary(SUMMARY_PATH)
results = load_results(RESULTS_PATH)
stale = summary_is_stale(summary, RESULTS_PATH)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Procurement intelligence · AI-assisted review</div>
      <h1>Turn a supplier quote into a decision-ready proposal.</h1>
      <p>RFQ Agent extracts quote line items, resolves them against a Bill of Materials,
      applies deterministic procurement checks, and puts a human approval step before action.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if summary and not stale:
    primary_model = summary.get("primary_model") or next(iter(summary.get("models", {})), None)
    model_data = (summary.get("models") or {}).get(primary_model or "", {})
    gold = model_data.get("gold") or {}
    synthetic = model_data.get("synthetic") or {}
    gold_accuracy = gold.get("line_match_accuracy")
    synthetic_accuracy = (synthetic.get("overall") or {}).get("line_match_accuracy")
    cost = gold.get("cost_per_100_quotes_usd")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Gold line match", f"{gold_accuracy:.1%}" if gold_accuracy is not None else "No run")
    m2.metric("Synthetic line match", f"{synthetic_accuracy:.1%}" if synthetic_accuracy is not None else "No run")
    m3.metric("Eval trials", f"{len(results):,}")
    m4.metric("Cost / 100 quotes", f"${cost:.4f}" if cost is not None else "Not recorded")
else:
    if stale:
        st.warning("Evaluation summary is stale. Re-run the eval suite before publishing aggregate metrics.")
    else:
        st.info("Evaluation artifacts are empty or not yet committed. Replay mode will become populated after the full eval suite runs.")

st.markdown('<div class="section-label">How it works</div>', unsafe_allow_html=True)
st.subheader("Four stages. Human judgment stays in the loop.")

c1, c2, c3, c4 = st.columns(4)
for column, number, title, text in [
    (c1, "01", "Extract", "LLM turns raw quote prose into typed QuoteLine objects."),
    (c2, "02", "Match", "Normalize part numbers first; use an LLM only for unresolved lines."),
    (c3, "03", "Check", "Detect missing lines, MOQ, lead time, substitutions and unclear prices."),
    (c4, "04", "Approve", "Pause for a reviewer to approve or reject the assembled proposal."),
]:
    with column:
        st.markdown(
            f'<div class="status-card"><strong>{number} · {title}</strong>'
            f'<span>{text}</span></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="section-label" style="margin-top:18px">Architecture</div>', unsafe_allow_html=True)
st.graphviz_chart(
    """
    digraph rfq {
      graph [rankdir=LR, bgcolor="transparent", pad="0.25", nodesep="0.45", ranksep="0.65"]
      node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="#dfe6f1",
            fontname="Helvetica", fontsize=10, fontcolor="#0b1830", penwidth=1.2, margin="0.16,0.12"]
      edge [color="#97a8c7", penwidth=1.2, arrowsize=0.7]

      quote [label="Supplier quote\nplain text"]
      bom [label="BOM\nCSV"]
      extract [label="Extract\nQuoteLines", fillcolor="#edf3ff", color="#3157d5"]
      match [label="Match\nexact + fallback", fillcolor="#edf3ff", color="#3157d5"]
      flags [label="Policy checks\npure Python", fillcolor="#eaf7f1", color="#177c58"]
      proposal [label="Proposal\nmatches + flags"]
      review [label="Human review\napprove / reject", fillcolor="#fff6df", color="#d48b16"]

      quote -> extract
      bom -> match
      extract -> match
      match -> flags
      flags -> proposal
      proposal -> review
    }
    """,
    use_container_width=True,
)

st.markdown('<div class="section-label">Built for reviewability</div>', unsafe_allow_html=True)
a, b, c = st.columns(3)
with a:
    st.markdown('<div class="info-card"><strong>Replay by default</strong><span>No API key, no provider call, and no runtime cost to explore committed results.</span></div>', unsafe_allow_html=True)
with b:
    st.markdown('<div class="info-card"><strong>Gold + synthetic</strong><span>Hand-labelled cases measure realism; deterministic generated cases measure broad behavior coverage.</span></div>', unsafe_allow_html=True)
with c:
    st.markdown('<div class="info-card"><strong>Human approval</strong><span>Every decision can be logged and later promoted into the correction workflow.</span></div>', unsafe_allow_html=True)
