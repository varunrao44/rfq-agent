# Run with: streamlit run ui/app.py
"""
RFQ Agent — Streamlit multi-page app entry point.

Four pages:
  1. Overview      — project summary, architecture, headline metrics
  2. Try It        — replay (or live) mode quote walkthrough
  3. Results       — model comparison and failure analysis
  4. Corrections   — approve/reject decision history

No API key is required for the default replay mode (requirements 14.1, 14.9).
"""

import streamlit as st
from pathlib import Path

THEME_PATH = Path(__file__).with_name("theme.css")
if THEME_PATH.exists():
    st.markdown(f"<style>{THEME_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.set_page_config(
    page_title="RFQ Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar header visible on every page
with st.sidebar:
    st.markdown("## 🤖 RFQ Agent")
    st.caption("Automated RFQ analysis · no API key required in replay mode")
    st.divider()

# Use the modern st.navigation API (Streamlit ≥ 1.36).
# Fall back to sidebar radio for older installations.
try:
    pages = [
        st.Page("pages/1_overview.py", title="Overview", icon="🏠"),
        st.Page("pages/2_try_it.py", title="Try It", icon="🧪"),
        st.Page("pages/3_results.py", title="Results", icon="📊"),
        st.Page("pages/4_corrections.py", title="Corrections", icon="✅"),
    ]
    pg = st.navigation(pages)
    pg.run()
except AttributeError:
    # Streamlit < 1.36 fallback: manual sidebar radio + dynamic import
    import importlib.util
    from pathlib import Path

    page_map = {
        "Overview": "pages/1_overview.py",
        "Try It": "pages/2_try_it.py",
        "Results": "pages/3_results.py",
        "Corrections": "pages/4_corrections.py",
    }

    with st.sidebar:
        selection = st.radio("Navigate", list(page_map.keys()))

    page_path = Path(__file__).parent / page_map[selection]
    spec = importlib.util.spec_from_file_location(selection, page_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
