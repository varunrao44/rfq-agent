# Design Document

## Overview

Phase 2 adds four subsystems around the existing rfq-agent core without touching the LangGraph workflow, Pydantic models, or CLI. The existing code is treated as a stable library.

**Four new subsystems:**

1. **`data_gen/`** — seeded, spec-first synthetic case generator.
2. **`eval_runner.py`** — multi-model runner with disk caching, cost tracking, and a deterministic failure classifier.
3. **`ui/`** — four-page Streamlit app with replay and optional live modes.
4. **Deployment** — `DEPLOY.md`, committed result files, Streamlit Community Cloud wiring.

**Key design decisions:**

- Ground truth is never derived from an LLM. The `CaseSpec` dataclass is the single source of truth; `expected.json` is computed from it programmatically.
- Evaluation caching is content-addressed (SHA-256 of model + prompt + input), so changing the prompt invalidates the cache automatically.
- Price normalisation is a pure function with no network calls; exchange rates are fixed constants with a documented date.
- The Streamlit app is stateless by default (replay mode from committed files). Live mode is an opt-in that never persists credentials.

---

## Architecture

```mermaid
flowchart TD
    subgraph data_gen
        Pool["parts_pool.py\nelectronics parts catalog"]
        Spec["CaseSpec builder\nbehaviours → spec"]
        Render["Template renderer\nspec → quote.txt"]
        Guard["Paraphrase guard\nverify numeric facts"]
        Pool --> Spec --> Render --> Guard
    end

    subgraph eval
        Runner["eval_runner.py\nN trials × M models"]
        Cache["outputs/cache/\nSHA-256 keyed JSON-L"]
        Classifier["failure_classifier.py\ndeterministic label assignment"]
        Runner --> Cache
        Runner --> Classifier
        Runner --> Results["outputs/results.jsonl\noutputs/summary.json"]
    end

    subgraph ui
        Overview["Overview page"]
        TryIt["Try It page\nreplay / live"]
        ResultsPage["Results page"]
        Corrections["Corrections page"]
        Results --> Overview
        Results --> ResultsPage
    end

    data_gen --> eval
    eval --> ui
    ExistingCore["rfq_agent/\n(unchanged)"] --> eval
    ExistingCore --> TryIt
```

---

## Project Structure (additions only)

```
data_gen/
├── __init__.py
├── __main__.py          # python -m data_gen generate ...
├── parts_pool.py        # fixed electronics parts catalog
├── behaviours.py        # SupplierBehaviour enum + per-behaviour spec builders
├── spec_builder.py      # CaseSpec dataclass + BOM + case assembly
├── renderer.py          # deterministic template → quote text
├── paraphrase_guard.py  # LLM paraphrase + fact verification
└── writer.py            # writes case dirs, expected.json, review markdown

data/
├── synthetic/           # 60 generated cases (case_easy_001/ ... case_hard_020/)
│   └── <case_id>/
│       ├── bom.csv
│       ├── quote.txt
│       └── expected.json
└── cases/               # Phase 1 hand-labelled (unchanged)

review/
└── needs_human_check.md # 15 sampled cases for manual review

eval_config.yaml         # model list + thresholds
eval_runner.py           # multi-model runner CLI
rfq_agent/
└── price_utils.py       # normalise_price, fixed FX rates
└── failure_classifier.py

ui/
├── app.py               # Streamlit entry point, page router
├── pages/
│   ├── 1_overview.py
│   ├── 2_try_it.py
│   ├── 3_results.py
│   └── 4_corrections.py
└── components/
    ├── proposal_view.py  # renders Proposal as Streamlit widgets
    └── metrics_charts.py # Altair/Plotly charts for Results page

outputs/
├── cache/               # response cache (gitignored except .gitkeep)
├── results.jsonl        # committed
└── summary.json         # committed

tests/
├── test_generator.py
├── test_failure_classifier.py
└── test_price_utils.py

DEPLOY.md
```

---

## Data Models

### New Pydantic / Dataclass Models

```python
# data_gen/spec_builder.py
@dataclass
class BomLineSpec:
    part_number: str
    description: str
    quantity_needed: int
    need_by_date: date

@dataclass
class SupplierLineSpec:
    bom_line: BomLineSpec
    behaviour: SupplierBehaviour   # enum member
    quoted_part_number: str        # may differ from bom pn
    unit_price: float | None
    currency: str                  # "USD" | "INR" | "EUR"
    price_lot_size: int            # 1 = per unit, 100 or 1000 = per lot
    quantity_offered: int
    moq: int | None
    lead_time_days: int | None
    is_substitute: bool
    is_missing: bool               # if True, line is omitted from quote

@dataclass
class CaseSpec:
    case_id: str
    tier: Literal["easy", "medium", "hard"]
    seed: int
    bom_lines: list[BomLineSpec]
    supplier_lines: list[SupplierLineSpec]  # one per non-missing bom line
    expected_matches: list[dict]            # same schema as expected.json
    expected_flags: list[dict]
```

```python
# rfq_agent/price_utils.py
class NormalisedPrice(BaseModel):
    unit_price_usd: float
    original_price: float
    original_currency: str
    lot_size: int
```

```python
# eval_runner.py (inline dataclass)
@dataclass
class TrialRecord:
    case_id: str
    model: str
    trial: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    line_match_accuracy: float
    price_extraction_accuracy: float | None
    flag_precision: float
    flag_recall: float
    failure_labels: list[str]
    set_type: str    # "gold" | "synthetic"
    tier: str        # "easy" | "medium" | "hard" | "gold"
```

### `eval_config.yaml` Schema

```yaml
primary_model: gemini-2.0-flash
gold_accuracy_threshold: 0.80
default_trials: 3

models:
  - name: gemini-2.0-flash
    provider: google-genai
    cost_per_1k_input_tokens: 0.000075
    cost_per_1k_output_tokens: 0.0003

  - name: gemini-1.5-flash
    provider: google-genai
    cost_per_1k_input_tokens: 0.000075
    cost_per_1k_output_tokens: 0.0003
```

### `outputs/summary.json` Schema

```json
{
  "generated_at": "2025-07-14T12:00:00Z",
  "models": {
    "gemini-2.0-flash": {
      "gold": {"line_match_accuracy": 0.0, "flag_precision": 0.0, "flag_recall": 0.0, "cost_per_100_quotes_usd": 0.0},
      "synthetic": {
        "overall": {"line_match_accuracy": 0.0, "flag_precision": 0.0, "flag_recall": 0.0},
        "by_tier": {
          "easy": {"line_match_accuracy": 0.0},
          "medium": {"line_match_accuracy": 0.0},
          "hard": {"line_match_accuracy": 0.0}
        }
      },
      "failure_counts": {"wrong_match": 0, "wrong_price": 0, "unit_error": 0, "currency_error": 0, "missed_flag": 0, "false_flag": 0, "hallucinated_line": 0, "missed_line": 0}
    }
  }
}
```

---

## Components and Interfaces

### `data_gen/parts_pool.py`

A module-level list of `~150` electronics parts covering:
- Resistors (E24 series values, through-hole and SMD)
- Capacitors (ceramic, electrolytic, film; various voltages)
- Logic ICs (555 timer, 74-series logic, op-amps)
- Microcontrollers (ATmega, STM32, RP2040 families)
- Connectors (JST, Molex, pin headers, USB)
- Voltage regulators (LM7805, AMS1117, LDO families)
- MOSFETs and BJTs (common signal transistors)

Each entry: `part_number`, `description`, `typical_unit_price_usd`, `typical_lead_time_days`, `typical_moq`.

### `data_gen/behaviours.py`

```python
class SupplierBehaviour(str, Enum):
    EXACT_MATCH       = "exact_match"
    PN_VARIANT        = "pn_variant"       # case/hyphen/space/suffix
    SUBSTITUTE        = "substitute"
    MISSING           = "missing"
    MOQ_ABOVE_NEED    = "moq_above_need"
    LEAD_TIME_TOO_LONG = "lead_time_too_long"
    PRICE_PER_LOT     = "price_per_lot"    # per 100 or 1000
    AMBIGUOUS_PRICE   = "ambiguous_price"  # price=None in extraction
    MULTI_CURRENCY    = "multi_currency"   # INR or EUR instead of USD
```

Each behaviour has a `apply(bom_line, rng) -> SupplierLineSpec` function that mutates part numbers or pricing deterministically using the provided `random.Random` instance.

### `data_gen/renderer.py`

Takes a `CaseSpec` and returns a quote string. Uses string templates per tier:
- **Easy**: numbered list, clean labels, one currency, minimal prose.
- **Medium**: email greeting + signature, some lines use different label formats ("Ref:", "P/N:", "Item:").
- **Hard**: multi-paragraph email, price-break tables, footnotes, irrelevant shipping/payment paragraphs, some lines split across line breaks.

No LLM is called here. The paraphrase pass is a separate optional step in `paraphrase_guard.py`.

### `data_gen/paraphrase_guard.py`

```python
def paraphrase_with_guard(
    quote_text: str,
    spec: CaseSpec,
    model_name: str,
    max_retries: int = 3,
) -> str:
    """LLM-paraphrase quote_text, verify all facts from spec survive."""
```

Verification checks:
1. Every `SupplierLineSpec.quoted_part_number` appears in paraphrased text (case-insensitive).
2. Every numeric value (prices, quantities, moqs, lead times) appears as a digit sequence in paraphrased text.

If verification fails after `max_retries`, returns the original template-rendered text unchanged.

### `rfq_agent/price_utils.py`

```python
# Fixed reference exchange rates (source: ECB, 2025-07-01)
FX_RATES_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.09,
    "INR": 0.012,
}

def normalise_price(
    unit_price: float | None,
    currency: str,
    raw_text: str,
) -> NormalisedPrice | None:
    """Detect lot pricing from raw_text, convert to USD per unit."""
```

Lot-size detection: scan `raw_text` with a regex for patterns like `/100`, `per 100`, `/1000`, `per thousand`, `per 1k`. Divide accordingly.

### `rfq_agent/failure_classifier.py`

```python
def classify_failures(
    predicted_matches: list[Match],
    predicted_flags: list[Flag],
    expected: dict,          # expected.json dict
    spec: CaseSpec | None,   # available for synthetic cases
) -> list[str]:
    """Return list of failure label strings for this trial."""
```

Label assignment rules (deterministic, no LLM):

| Label | Trigger |
|---|---|
| `wrong_match` | predicted `bom_part_number` ≠ expected `bom_part_number` for a quote line |
| `missed_line` | a BOM part number in expected.matches has no predicted match |
| `hallucinated_line` | predicted match references a BOM part not in expected.matches |
| `wrong_price` | normalised unit price differs from spec by > 1% |
| `unit_error` | raw price value is correct but lot normalisation was not applied |
| `currency_error` | normalised USD amount is wrong due to incorrect currency conversion |
| `missed_flag` | flag in expected.flags absent from predicted flags |
| `false_flag` | flag in predicted flags absent from expected.flags |

### `eval_runner.py`

CLI: `python eval_runner.py --models gemini-2.0-flash --trials 3 --set synthetic`

Steps per case per model per trial:
1. Check cache. If hit, deserialise and return.
2. Build initial `GraphState` from case's `bom.csv` and `quote.txt`.
3. Call `extract_quote(state)` then `match_to_bom(state)` directly (no LangGraph interrupt).
4. Record token counts from `AIMessage.usage_metadata` if available.
5. Run `flag_issues(state)`.
6. Compute metrics against `expected.json`.
7. Run `classify_failures`.
8. Write to cache; append to `results.jsonl`.

After all trials: aggregate into `summary.json`.

### Streamlit UI

#### `ui/pages/2_try_it.py`

```
State machine:
  REPLAY → load run from results.jsonl for selected case_id + model
  LIVE   → build GraphState, call nodes directly, stream progress
```

The Approve/Reject widget calls the same `human_approval` node logic (write to `decisions.jsonl`) but without the LangGraph interrupt (UI handles the interaction itself).

#### `ui/components/proposal_view.py`

Renders a `Proposal` using `st.dataframe` for matches and `st.warning`/`st.error` for flags. Confidence < 0.7 shown in amber, < 0.5 in red.

#### `ui/pages/3_results.py`

Uses Altair for the failure-type bar chart. The model comparison table is a `st.dataframe` with column config for formatting. The drill-down is an `st.expander` per failed case.

---

## Correctness Properties

### Property 1: Generator Determinism

For any seed `s`, two independent calls to `generate(seed=s)` produce identical `CaseSpec` objects and identical rendered quote files.

**Test strategy:** Run the generator twice with seed=42 in `tests/test_generator.py`, compare `CaseSpec` JSON serialisations with `==`. No LLM or network call needed (paraphrase pass skipped in tests). **Validates: Requirements 11.8**

### Property 2: Spec Fact Coverage

For every `SupplierLineSpec` in a `CaseSpec`, the rendered quote text contains the `quoted_part_number` and all non-None numeric fields.

**Test strategy:** Parametrised test over a small sample of generated cases; asserts regex presence of each numeric fact. No LLM call needed. **Validates: Requirements 11.6**

---

## Data Models

*(See the Data Models section above — all models are defined there in full.)*

---

## Error Handling

| Error condition | Behaviour |
|---|---|
| Paraphrase guard fails all retries | Falls back to template text; logs a warning |
| Cache write fails (disk full) | Logs warning; run proceeds without caching |
| LLM API error during eval run | Trial marked as failed with label `api_error`; runner continues |
| `outputs/summary.json` missing at UI startup | UI shows an error banner in the results and corrections pages; Try It (replay) also shows a banner; Overview degrades gracefully |
| `ENABLE_LIVE=true` but no key pasted | UI shows inline prompt; never crashes |
| Token count unavailable from provider | `input_tokens` and `output_tokens` recorded as -1; cost recorded as -1.0 |

---

## Testing Strategy

| Component | Test file | LLM needed? |
|---|---|---|
| Generator determinism | `tests/test_generator.py` | No |
| Spec fact coverage | `tests/test_generator.py` | No |
| Failure classifier (all 8 labels) | `tests/test_failure_classifier.py` | No |
| `normalise_price` (5 scenarios) | `tests/test_price_utils.py` | No |
| Gold accuracy threshold (pytest gate) | `tests/test_eval_threshold.py` (existing, extended) | No (uses committed summary.json) |
