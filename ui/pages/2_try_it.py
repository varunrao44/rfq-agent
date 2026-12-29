"""Try It page — browse cases, replay results, and approve/reject proposals."""

from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

# ---------------------------------------------------------------------------
# Path setup — make the workspace root importable so ui.components works
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ui.components.proposal_view import render_proposal  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DATA_CASES_DIR = _REPO_ROOT / "data" / "cases"
_DATA_SYNTHETIC_DIR = _REPO_ROOT / "data" / "synthetic"
_RESULTS_JSONL = _REPO_ROOT / "outputs" / "results.jsonl"
_DECISIONS_JSONL = _REPO_ROOT / "outputs" / "decisions.jsonl"
_EVAL_CONFIG = _REPO_ROOT / "eval_config.yaml"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Try It — RFQ Agent", layout="wide")
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Interactive review</div>
      <h1>Inspect one quote from BOM to decision.</h1>
      <p>Replay a committed eval case for instant, zero-cost review, or enable live mode for a real provider call.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _discover_cases() -> list[tuple[str, str]]:
    """Return sorted list of (label, case_id) tuples."""
    cases: list[tuple[str, str]] = []
    if _DATA_CASES_DIR.is_dir():
        for path in sorted(_DATA_CASES_DIR.iterdir()):
            if path.is_dir() and (path / "expected.json").exists():
                cases.append((f"gold: {path.name}", path.name))
    if _DATA_SYNTHETIC_DIR.is_dir():
        for path in sorted(_DATA_SYNTHETIC_DIR.iterdir()):
            if path.is_dir() and (path / "expected.json").exists():
                cases.append((f"synthetic: {path.name}", path.name))
    return cases


def _resolve_case_dir(case_id: str) -> Path | None:
    for root in (_DATA_CASES_DIR, _DATA_SYNTHETIC_DIR):
        candidate = root / case_id
        if candidate.is_dir():
            return candidate
    return None


def _load_eval_config() -> dict:
    try:
        if _EVAL_CONFIG.exists():
            with _EVAL_CONFIG.open() as f:
                return yaml.safe_load(f) or {}
    except Exception:
        pass
    return {}


def _config_value(name: str, default: str = "") -> str:
    """Read config from Streamlit secrets or process environment."""
    try:
        secret_value = st.secrets.get(name)
        if secret_value:
            return str(secret_value)
    except Exception:
        pass
    return os.environ.get(name, default)


def _set_provider_key(provider: str, api_key: str) -> None:
    provider = provider.lower()
    if provider in ("google", "google-genai", "google_genai"):
        os.environ["GOOGLE_API_KEY"] = api_key
    elif provider == "openai":
        os.environ["OPENAI_API_KEY"] = api_key
    elif provider == "anthropic":
        os.environ["ANTHROPIC_API_KEY"] = api_key


def _load_results_index() -> list[dict]:
    if not _RESULTS_JSONL.exists():
        return []
    records: list[dict] = []
    try:
        with _RESULTS_JSONL.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    except Exception:
        pass
    return records


def _find_replay_record(records: list[dict], case_id: str, model: str) -> dict | None:
    matches = [r for r in records if r.get("case_id") == case_id and r.get("model") == model]
    if not matches:
        return None
    matches.sort(key=lambda r: r.get("trial", 0), reverse=True)
    return matches[0]


def _record_decision(case_id: str, decision: str, proposal_dict: dict | None, model: str) -> None:
    record = {
        "case_id": case_id,
        "decision": decision,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "model": model,
    }
    _DECISIONS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with _DECISIONS_JSONL.open("a") as fh:
        fh.write(json.dumps(record) + "\n")
    st.success(f"Decision recorded: **{decision}** for case `{case_id}`.")


def _case_source(selected_label: str) -> str:
    """Return a readable source label from a case selectbox option."""
    return selected_label.split(":", 1)[0].title()


def _run_live(case_dir: Path) -> dict | None:
    """Run the agent live using MODEL_NAME/MODEL_PROVIDER from .env."""
    bom_path = case_dir / "bom.csv"
    quote_path = case_dir / "quote.txt"

    if not bom_path.exists() or not quote_path.exists():
        st.error("Case directory is missing bom.csv or quote.txt.")
        return None

    try:
        # Load a local .env only as a fallback; Streamlit secrets are handled above.
        from dotenv import load_dotenv
        load_dotenv(_REPO_ROOT / ".env", override=False)

        from rfq_agent.state import GraphState
        from rfq_agent.nodes.extract_quote import extract_quote
        from rfq_agent.nodes.match_to_bom import match_to_bom
        from rfq_agent.nodes.flag_issues import flag_issues
        from rfq_agent.loaders import load_bom

        bom_lines = load_bom(str(bom_path))
        quote_text = quote_path.read_text()

        state: GraphState = {
            "bom_path": str(bom_path),
            "quote_path": str(quote_path),
            "bom_lines": bom_lines,
            "quote_text": quote_text,
            "quote_lines": [],
            "matches": [],
            "flags": [],
            "proposal": None,
            "decision": None,
            "decision_reason": None,
        }

        with st.spinner("Extracting quote lines…"):
            state = extract_quote(state)
        with st.spinner("Matching to BOM…"):
            state = match_to_bom(state)
        with st.spinner("Flagging issues…"):
            state = flag_issues(state)

        proposal = state.get("proposal")
        if proposal is None:
            return None
        if hasattr(proposal, "model_dump"):
            return proposal.model_dump()
        if isinstance(proposal, dict):
            return proposal
        return None

    except Exception as exc:
        st.error(f"Live run failed: {exc}")
        return None


# ---------------------------------------------------------------------------
# Case discovery
# ---------------------------------------------------------------------------
cases = _discover_cases()

if not cases:
    st.warning(
        "No eval cases found. Expected directories under `data/cases/` or "
        "`data/synthetic/` each containing an `expected.json` file."
    )
    st.stop()

labels = [label for label, _ in cases]
case_id_map = {label: case_id for label, case_id in cases}

# ---------------------------------------------------------------------------
# Eval config — model list
# ---------------------------------------------------------------------------
eval_config = _load_eval_config()
primary_model: str = eval_config.get("primary_model", "qwen3:4b-instruct")
model_names: list[str] = [m["name"] for m in eval_config.get("models", [])] or [primary_model]

# ---------------------------------------------------------------------------
# Layout: left inputs | right results
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1, 2])

with left_col:
    st.markdown('<div class="section-label">1 · Select a case</div>', unsafe_allow_html=True)
    selected_label = st.selectbox("Select a case", labels, key="case_label")
    selected_case_id = case_id_map[selected_label]
    case_dir = _resolve_case_dir(selected_case_id)

    bom_path = case_dir / "bom.csv" if case_dir else None
    if bom_path and bom_path.exists():
        st.markdown("**Bill of Materials**")
        try:
            bom_df = pd.read_csv(bom_path)
            st.dataframe(bom_df, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not load BOM: {exc}")
    else:
        st.info("No bom.csv found for this case.")

    quote_path = case_dir / "quote.txt" if case_dir else None
    if quote_path and quote_path.exists():
        st.markdown("**Raw Quote**")
        st.text_area(
            label="quote_raw",
            value=quote_path.read_text(),
            height=300,
            disabled=True,
            label_visibility="collapsed",
        )
    else:
        st.info("No quote.txt found for this case.")

with right_col:
    st.markdown('<div class="section-label">2 · Review the proposal</div>', unsafe_allow_html=True)

    live_enabled = _config_value("ENABLE_LIVE", "false").lower() == "true"

    if live_enabled:
        live_mode = st.toggle("🟢 Live Mode", value=False, key="live_toggle")
    else:
        live_mode = False
        st.markdown('<span class="pill pill-live">Replay mode · no API call</span>', unsafe_allow_html=True)

    if not live_mode:
        st.caption("Committed eval artifact")

    # Model selector (replay mode only)
    if not live_mode:
        default_idx = model_names.index(primary_model) if primary_model in model_names else 0
        selected_model = st.selectbox("Model", model_names, index=default_idx, key="model_selector")
    else:
        selected_model = primary_model

    # Results
    proposal_dict: dict | None = None
    result_available = False

    if live_mode:
        if case_dir is None:
            st.error("Case directory not found.")
        else:
            model_name = _config_value("MODEL_NAME", "gemini-3.1-flash-lite")
            provider = _config_value("MODEL_PROVIDER", "google-genai")
            os.environ["MODEL_NAME"] = model_name
            os.environ["MODEL_PROVIDER"] = provider
            key_env_name = {
                "google": "GOOGLE_API_KEY",
                "google-genai": "GOOGLE_API_KEY",
                "google_genai": "GOOGLE_API_KEY",
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
            }.get(provider.lower())

            if key_env_name:
                key_value = st.text_input(
                    "API key",
                    type="password",
                    key="live_api_key",
                    help="Stored only in this browser session.",
                )
                if key_value:
                    _set_provider_key(provider, key_value)
                elif not _config_value(key_env_name):
                    st.warning(f"Enter a {provider} API key to run live.")

            if st.button("▶ Run Agent", key="run_live_btn"):
                proposal_dict = _run_live(case_dir)
                if proposal_dict is not None:
                    st.session_state["live_proposal"] = proposal_dict
                    st.session_state["live_case_id"] = selected_case_id
                    st.session_state["live_model"] = selected_model
                    st.session_state["live_timestamp"] = (
                        datetime.datetime.now(datetime.timezone.utc).isoformat()
                    )

            if (
                st.session_state.get("live_case_id") == selected_case_id
                and "live_proposal" in st.session_state
            ):
                proposal_dict = st.session_state["live_proposal"]

        if proposal_dict is not None:
            result_available = True
            render_proposal(
                proposal_dict,
                case_id=selected_case_id,
                source=_case_source(selected_label),
                model=st.session_state.get("live_model", selected_model),
                mode="Live",
                timestamp=st.session_state.get("live_timestamp"),
            )

    else:
        all_records = _load_results_index()
        record = _find_replay_record(all_records, selected_case_id, selected_model)

        if record is None:
            st.info("No replay data for this case. Run the eval runner first.")
        else:
            proposal_dict = record.get("proposal")
            if proposal_dict:
                result_available = True
                render_proposal(
                    proposal_dict,
                    case_id=selected_case_id,
                    source=_case_source(selected_label),
                    model=selected_model,
                    mode="Replay",
                )
            else:
                matches = record.get("matches", [])
                flags = record.get("flags", [])
                if matches or flags:
                    proposal_dict = {
                        "summary": record.get("summary", ""),
                        "matches": matches,
                        "flags": flags,
                    }
                    result_available = True
                    render_proposal(
                        proposal_dict,
                        case_id=selected_case_id,
                        source=_case_source(selected_label),
                        model=selected_model,
                        mode="Replay",
                    )
                else:
                    st.info("No replay data for this case. Run the eval runner first.")

    # Approve / Reject
    st.divider()
    st.subheader("Decision")
    if not result_available:
        st.caption("Load results above to enable the approve/reject widget.")
    else:
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("✅ Approve", key="approve_btn", use_container_width=True):
                _record_decision(selected_case_id, "approved", proposal_dict, selected_model)
        with btn_col2:
            if st.button("❌ Reject", key="reject_btn", use_container_width=True):
                _record_decision(selected_case_id, "rejected", proposal_dict, selected_model)
