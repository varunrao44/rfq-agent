# rfq-agent

> **Live demo:** Deploy this repository to Streamlit Community Cloud to publish a replayable demo.

| Model | Gold Accuracy | Synthetic Accuracy | Cost / 100 Quotes |
|---|---|---|---|
| `gemini-3.1-flash-lite` | 100% line-match | 99.94% line-match | $0.00117 |

> Metrics are generated from committed eval artifacts by `python eval_runner.py`.
> This run evaluated 20 hand-labelled gold cases and 60 synthetic cases, with three trials
> per case. Gold flag precision/recall are 50.0%/93.3%; synthetic flag precision/recall are
> 47.1%/54.3%. These are distinct from line-match accuracy and expose flagging gaps.

---

The rfq-agent reads a supplier quote in plain text, extracts every quoted line item using an LLM, and matches each line to a buyer's Bill of Materials — flagging procurement problems like missing lines, MOQ violations, substitute parts, ambiguous prices, and lead-time overruns. A multi-page Streamlit app lets reviewers explore the results, replay precomputed runs without an API key, and approve or reject proposals. The project ships with a seeded synthetic data generator and a multi-model evaluation runner so accuracy numbers are reproducible and cost-tracked.

---

## Architecture

The core pipeline is a four-node [LangGraph](https://langchain-ai.github.io/langgraph/) `StateGraph` that processes one quote end-to-end:

```
load BOM + quote text
        │
        ▼
  ┌─────────────┐
  │ extract_quote│  LLM → list[QuoteLine]
  └─────────────┘
        │
        ▼
  ┌─────────────┐
  │match_to_bom │  exact match first; LLM fallback for near-misses
  └─────────────┘
        │
        ▼
  ┌─────────────┐
  │ flag_issues │  pure-Python checks → list[Flag]
  └─────────────┘
        │
        ▼
  ┌──────────────┐
  │human_approval│  prints Proposal; waits for approve / reject
  └──────────────┘
```

**Key modules:**

| Path | Role |
|---|---|
| `rfq_agent/nodes/extract_quote.py` | LLM extraction — structured output via Pydantic v2 |
| `rfq_agent/nodes/match_to_bom.py` | Exact + fuzzy BOM matching, `normalise_part` for part-number normalisation |
| `rfq_agent/nodes/flag_issues.py` | Five deterministic flag checks (MOQ, lead time, missing, substitute, price) |
| `rfq_agent/nodes/human_approval.py` | LangGraph interrupt for human-in-the-loop |
| `rfq_agent/price_utils.py` | Per-unit price normalisation with lot-size detection and fixed FX rates |
| `rfq_agent/failure_classifier.py` | Deterministic error labelling for eval |
| `data_gen/` | Seeded synthetic case generator |
| `eval_runner.py` | Multi-model eval loop with caching and cost tracking |
| `ui/app.py` | Four-page Streamlit frontend |

---

## Evaluation Methodology

### Data Generation

Synthetic cases are produced by `python -m data_gen generate --seed <int> --out data/synthetic/`. The generator:

1. Draws 4 distinct BOMs of 30–40 lines each from a fixed pool of ~150 realistic electronics parts defined in `data_gen/parts_pool.py` (resistors, capacitors, ICs, connectors, regulators, MCUs, MOSFETs).
2. For each BOM line, samples one or more **supplier behaviours** from a fixed set of 9:

   | Behaviour | What the supplier does |
   |---|---|
   | `exact_match` | Quotes the exact BOM part number |
   | `pn_variant` | Changes case, removes hyphens, adds a suffix (e.g. `-ND`, `-TR`) |
   | `substitute` | Quotes a different part number entirely |
   | `missing` | Omits the line from the quote |
   | `moq_above_need` | MOQ exceeds the required quantity |
   | `lead_time_too_long` | Delivery date would miss the BOM need-by date |
   | `price_per_lot` | States price per 100 or 1000 units instead of per unit |
   | `ambiguous_price` | No parseable unit price in the quote line |
   | `multi_currency` | Prices in INR or EUR instead of USD |

3. Assigns difficulty tiers controlling how many messy behaviours appear per quote:
   - **Easy** — at most 2 messy behaviours, minimal prose.
   - **Medium** — 3–5 messy behaviours, greeting and signature.
   - **Hard** — 6+ messy behaviours, long preamble, price breaks, irrelevant paragraphs.
4. Produces 20 cases per tier (4 BOMs × 5 cases per BOM) for **60 cases total**.
5. Writes `bom.csv`, `quote.txt`, and `expected.json` for each case. Ground truth is derived directly from the `CaseSpec` dataclass — never by running an LLM against the rendered quote.

The generation is **fully deterministic** for a fixed seed: identical seed → bit-for-bit identical output files.

### Gold vs Synthetic

The evaluation suite contains two separate case sets:

- **Gold set** — hand-labelled cases in `data/cases/` written against real (or realistic) supplier quotes. These are the primary accuracy baseline. The generator never touches this directory.
- **Gold set size** — the current gold set contains 20 hand-labelled cases (`case1` through `case20`) covering exact matches, part-number variants, missing lines, MOQ violations, substitutions, unclear prices, lead-time overruns, lot pricing, EUR/INR/USD quotes, unsolicited extra lines, and mixed text formats.
- **Synthetic set** — 60 programmatically generated cases in `data/synthetic/`. These provide broad coverage of supplier behaviours across difficulty tiers, but the quotes are template-rendered rather than drawn from real supplier emails.

The two sets are always reported separately. A model can score well on synthetic and poorly on gold (or vice versa), and both numbers are meaningful for different reasons.

### Metrics

| Metric | Definition |
|---|---|
| **Line-match accuracy** | Fraction of expected BOM↔quote pairings the model produced correctly (normalised part numbers must match). |
| **Price extraction accuracy** | Fraction of matched lines where the extracted unit price, after lot-size normalisation and currency conversion, is within 1% of the ground-truth price. |
| **Flag precision** | Fraction of predicted flag types that appear in the expected flag set. |
| **Flag recall** | Fraction of expected flag types that the model predicted. |
| **All-trials correct** | True only when every trial for a given case produced fully correct matches and flags. |
| **Cost / 100 quotes** | Mean estimated cost per trial × 100, using token counts from `AIMessage.usage_metadata` and the per-token rates in `eval_config.yaml`. |

The failure classifier labels individual errors as: `wrong_match`, `missed_line`, `hallucinated_line`, `wrong_price`, `unit_error`, `currency_error`, `missed_flag`, `false_flag`.

---

## How to Run Locally

### 1. Install

```bash
git clone <repo>
cd rfq-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
MODEL_NAME=gemini-3.1-flash-lite
MODEL_PROVIDER=google-genai
GOOGLE_API_KEY=your-key-here
```

`MODEL_NAME` and `MODEL_PROVIDER` are passed to LangChain's `init_chat_model()`. Any provider-model pair that LangChain supports works here — set the matching API key variable (e.g. `OPENAI_API_KEY` for OpenAI, `ANTHROPIC_API_KEY` for Anthropic).

### 3. Run the agent on a single quote

```bash
python -m rfq_agent run --bom data/bom.csv --quote data/quotes/case1.txt
```

At the approval prompt, type `approve` or `reject` (optionally followed by a reason). The decision is appended to `outputs/decisions.jsonl`.

### 4. Run the Streamlit UI

```bash
streamlit run ui/app.py
```

No API key is needed to browse the Overview, Results, and Corrections pages in replay mode. The Try It page works in replay mode too — it loads precomputed results from `outputs/results.jsonl` without calling any LLM.

To enable Live Mode (run the agent in real time from the browser):

```bash
ENABLE_LIVE=true streamlit run ui/app.py
```

Live mode shows a password field for the provider API key. The key is kept in
Streamlit session state for the browser session and is not written to disk.
Replay mode remains the recommended public demo mode because it requires no API key
and uses committed results from `outputs/results.jsonl`.

### 5. Run the evaluation runner

```bash
python eval_runner.py
```

This iterates over all cases in `data/cases/` and `data/synthetic/`, runs the extraction and matching pipeline for each model defined in `eval_config.yaml`, and writes results to `outputs/results.jsonl` and `outputs/summary.json`.

Useful flags:

```bash
python eval_runner.py --set gold             # gold cases only
python eval_runner.py --models gemini-3.1-flash-lite  # one model
python eval_runner.py --trials 1             # one trial per case (faster)
python eval_runner.py --no-cache             # bypass disk cache
```

### 6. Run tests

```bash
pytest
```

All tests run offline — no API key required.

---

## How to Add an Eval Case

Eval cases live in `data/cases/`. Each case is a directory containing three files.

**Step 1 — Create the directory:**

```bash
mkdir data/cases/case2
```

**Step 2 — Write the supplier quote:**

Place the raw quote text in `data/cases/case2/quote.txt`. It can be a real supplier email, a cleaned-up excerpt, or a manually written example.

**Step 3 — Run the agent to inspect its output:**

```bash
python -m rfq_agent run --bom data/bom.csv --quote data/cases/case2/quote.txt
```

Review what the agent extracted, matched, and flagged.

**Step 4 — Write the expected output:**

Create `data/cases/case2/expected.json` with hand-labelled ground truth:

```json
{
  "matches": [
    {
      "quote_part_number": "abc123",
      "bom_part_number": "ABC-123",
      "confidence_min": 0.9,
      "unit_price": 1.25,
      "currency": "USD"
    }
  ],
  "flags": [
    {"type": "MISSING_LINE",     "bom_part_number": "IC-NE555"},
    {"type": "MOQ_ABOVE_NEED",   "bom_part_number": "CAP-470UF"},
    {"type": "SUBSTITUTE_PART",  "bom_part_number": "CONN-JST-2"}
  ]
}
```

**`matches` fields:**

| Field | Description |
|---|---|
| `quote_part_number` | Part number as it appears in the supplier quote |
| `bom_part_number` | Corresponding part number from `bom.csv` |
| `confidence_min` | Minimum acceptable confidence score (0.0–1.0) |
| `unit_price` | Expected unit price (used for price extraction accuracy) |
| `currency` | Currency of the expected price (default `USD`) |

**`flags` fields:**

| Field | Description |
|---|---|
| `type` | One of the valid flag types (see below) |
| `bom_part_number` | BOM part the flag is raised against |

**Valid flag types:**

| Type | Meaning |
|---|---|
| `MOQ_ABOVE_NEED` | Supplier's minimum order quantity exceeds the required quantity |
| `LEAD_TIME_TOO_LONG` | Delivery would miss the BOM need-by date |
| `MISSING_LINE` | A BOM part has no corresponding line in the quote |
| `SUBSTITUTE_PART` | Supplier is offering a substitute rather than the exact part |
| `PRICE_UNCLEAR` | Unit price could not be extracted from the quote line |

**Step 5 — Verify the case loads correctly:**

```bash
python eval_runner.py --set gold --trials 1
```

The new case will be included automatically.

---

## Limitations

**Most eval data is synthetic.** The 60 cases in `data/synthetic/` are generated from deterministic templates seeded by `random.Random`. They cover the nine specified supplier behaviours well, but they do not capture the full variety of real supplier quote formats — irregular whitespace, non-standard field ordering, mixed-language text, scanned-and-OCR'd PDFs, and so on. Accuracy numbers reported on the synthetic set reflect behaviour on these constructed cases, not performance on real supplier quotes.

**Gold data is still limited.** The hand-labelled gold set now contains 20 realistic cases across the main procurement behavior families. This is a stronger baseline than a handful of examples, but it is not yet a large production benchmark; treat aggregate accuracy with uncertainty and continue expanding the gold set with held-out real supplier quotes.

**FX rates are fixed.** Currency conversion for INR and EUR prices uses reference rates hardcoded in `rfq_agent/price_utils.py`. Real supplier quotes may use rates that differ from these constants, so price extraction accuracy for multi-currency quotes may be artificially high or low depending on rate drift.

**Latency and cost figures are estimates.** Token counts come from `AIMessage.usage_metadata` where available. Some providers do not populate this field, in which case the runner records `-1` for token counts and `$0.00` for estimated cost. The cost figures in `eval_config.yaml` are list prices at the time the config was written and may not reflect current pricing.

---

## Project Structure

```
rfq-agent/
├── data/
│   ├── bom.csv                     # Buyer's Bill of Materials (Phase 1 gold set)
│   ├── quotes/                     # Ad-hoc quote files for manual runs
│   ├── cases/                      # Hand-labelled gold eval cases
│   │   └── case1/
│   │       ├── quote.txt           # Supplier quote text
│   │       └── expected.json       # Hand-labelled ground truth
│   └── synthetic/                  # 60 generated eval cases (60 dirs)
│       └── case_easy_001/
│           ├── bom.csv
│           ├── quote.txt
│           └── expected.json
├── data_gen/                       # Synthetic case generator
│   ├── parts_pool.py               # ~150 electronics parts pool
│   ├── behaviours.py               # SupplierBehaviour enum + apply_behaviour()
│   ├── spec_builder.py             # CaseSpec builder
│   ├── renderer.py                 # Template-based quote renderer
│   ├── paraphrase_guard.py         # Optional LLM paraphrase with fact check
│   ├── writer.py                   # Writes bom.csv / quote.txt / expected.json
│   └── __main__.py                 # CLI entry point
├── rfq_agent/
│   ├── __main__.py                 # Entry point for `python -m rfq_agent`
│   ├── cli.py                      # Click `run` command
│   ├── config.py                   # Constants (thresholds, file paths)
│   ├── graph.py                    # LangGraph StateGraph definition
│   ├── loaders.py                  # BOM CSV and quote text loaders
│   ├── models.py                   # Pydantic v2 models
│   ├── state.py                    # GraphState TypedDict
│   ├── price_utils.py              # Price normalisation (lot size + FX)
│   ├── failure_classifier.py       # Deterministic error labeller
│   └── nodes/
│       ├── extract_quote.py        # LLM extraction node
│       ├── match_to_bom.py         # Exact + LLM matching node
│       ├── flag_issues.py          # Pure-Python flag detection node
│       └── human_approval.py       # Human-in-the-loop approval node
├── ui/
│   ├── app.py                      # Streamlit entry point
│   ├── components/
│   │   ├── proposal_view.py        # Match and flag rendering
│   │   └── metrics_charts.py       # Altair charts for the Results page
│   └── pages/
│       ├── 1_overview.py           # Architecture + headline numbers
│       ├── 2_try_it.py             # Case explorer (replay + live modes)
│       ├── 3_results.py            # Model comparison and failure breakdown
│       └── 4_corrections.py        # Approve/reject decision history
├── outputs/
│   ├── results.jsonl               # One record per eval trial (committed)
│   ├── summary.json                # Aggregated metrics per model (committed)
│   ├── decisions.jsonl             # Approve/reject log from CLI and UI
│   └── cache/                      # LLM response cache (git-ignored)
├── tests/
│   ├── test_normalise.py           # Unit tests for normalise_part
│   ├── test_flags.py               # Unit tests for each flag type
│   ├── test_eval_threshold.py      # Gold accuracy regression test
│   ├── test_generator.py           # Determinism + fact coverage tests
│   ├── test_failure_classifier.py  # One test per failure label (8 total)
│   └── test_price_utils.py         # normalise_price unit tests
├── review/
│   └── needs_human_check.md        # 15 sampled synthetic cases for spot-check
├── eval_runner.py                  # Multi-model evaluation runner
├── eval_config.yaml                # Model list, cost rates, accuracy thresholds
├── eval.py                         # Phase 1 evaluation harness (gold set only)
├── conftest.py                     # pytest fixtures
├── requirements.txt                # Pinned dependencies
├── DEPLOY.md                       # Streamlit Community Cloud deployment guide
└── .env.example                    # Environment variable template
```

---

## Deployment

See [DEPLOY.md](DEPLOY.md) for step-by-step Streamlit Community Cloud deployment instructions. The app works fully in replay mode with no secrets configured — all four pages load from the committed `outputs/results.jsonl` and `outputs/summary.json` files.
