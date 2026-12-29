# Deployment Guide — RFQ Agent

## Streamlit Community Cloud

### Prerequisites

- A GitHub account with this repository pushed
- A Streamlit Community Cloud account (free tier at [streamlit.io/cloud](https://streamlit.io/cloud))

### Steps

1. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**
2. Connect your GitHub account and select this repository
3. Set the **Main file path** to `ui/app.py`
4. Click **Deploy**

The app deploys in replay mode with no secrets required. All four pages render
immediately from the committed `outputs/results.jsonl` and `outputs/summary.json`
files.

### Optional Secrets

Add secrets in the Streamlit Cloud dashboard under **Settings → Secrets** in TOML
format. These are only needed to enable server-configured Live Mode (running the agent
against a real LLM at request time). For a public demo, the safer default is to leave
live mode disabled and use replay mode.

```toml
MODEL_NAME = "gemini-3.1-flash-lite"
MODEL_PROVIDER = "google_genai"
GOOGLE_API_KEY = "your-api-key-here"
```

> **Note:** API keys entered in Live Mode are stored only in `st.session_state` for
> the duration of the browser session and are never written to disk or logs.

### Environment Flags

| Flag | Default | Effect |
|---|---|---|
| `ENABLE_LIVE` | `false` | Set to `true` to show the Live Mode toggle on the Try It page |
| `DEV_MODE` | `false` | Set to `true` to show the export button on the Corrections page |

Set these in the same **Settings → Secrets** TOML block:

```toml
ENABLE_LIVE = "true"
DEV_MODE = "true"
```

### Local Development

```bash
pip install -r requirements.txt
streamlit run ui/app.py
```

To run with live mode enabled locally, set the environment variables before starting:

```bash
ENABLE_LIVE=true GOOGLE_API_KEY=your-api-key streamlit run ui/app.py
```

### Notes

- The app works fully in replay mode with no API key; all four pages are functional
- API keys are never written to disk; they live only in `st.session_state`
- `outputs/cache/` is git-ignored; `outputs/results.jsonl` and `outputs/summary.json`
  are committed and serve as the data source for replay mode
- To regenerate the eval data, run `python -m data_gen generate --seed 42 --out data/synthetic/`
  followed by `python eval_runner.py`
