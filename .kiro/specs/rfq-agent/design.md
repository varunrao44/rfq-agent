# Design Document

## Overview

rfq-agent is a four-node LangGraph pipeline that turns a messy supplier quote into a structured, human-reviewed procurement proposal. The workflow is strictly linear with one interrupt: a buyer triggers a run from the CLI, the agent extracts, matches, and flags, then pauses for explicit human approval before writing a decision record. Nothing is applied automatically.

**Key design decisions:**

1. **LLM use is minimised.** Extraction and unmatched-line fuzzy matching are the only LLM calls. Flag detection and exact matching are pure Python for speed, cost control, and testability.
2. **LangGraph interrupt** handles the approval step, keeping workflow state intact and making future replay or resume straightforward.
3. **Pydantic v2** enforces schema correctness at every boundary; `with_structured_output` feeds the LLM response directly into validated model instances.
4. **Provider-agnostic.** `init_chat_model` with env-var configuration lets users swap models without touching source code.

---

## Architecture

```mermaid
flowchart TD
    CLI["CLI\npython -m rfq_agent run"] --> GS["Graph State\nGraphState (TypedDict)"]
    GS --> N1["Node 1: extract_quote\nLLM · structured output"]
    N1 --> N2["Node 2: match_to_bom\nExact Python + LLM fallback"]
    N2 --> N3["Node 3: flag_issues\nPure Python"]
    N3 --> N4["Node 4: human_approval\nLangGraph interrupt"]
    N4 -->|"approve / reject"| OUT["outputs/decisions.jsonl"]
```

### Data flow through graph state

```
bom_lines: list[BomLine]        # loaded before graph entry
quote_text: str                  # loaded before graph entry
quote_lines: list[QuoteLine]     # written by extract_quote
matches: list[Match]             # written by match_to_bom
flags: list[Flag]                # written by flag_issues
proposal: Proposal | None        # written by flag_issues
decision: str | None             # written by human_approval
decision_reason: str | None      # written by human_approval
bom_path: str                    # metadata for decisions.jsonl
quote_path: str                  # metadata for decisions.jsonl
```

---

## Project Structure

```
rfq_agent/
├── __init__.py
├── __main__.py          # entry point: delegates to cli.py
├── cli.py               # Click CLI, loads BOM + quote, runs graph
├── config.py            # constants: thresholds, default paths
├── models.py            # Pydantic v2 models
├── graph.py             # LangGraph graph construction + compile
└── nodes/
    ├── __init__.py
    ├── extract_quote.py
    ├── match_to_bom.py
    ├── flag_issues.py
    └── human_approval.py

data/
├── bom.csv              # sample BOM
├── quotes/
│   └── case1.txt        # sample quote (also used in eval case 1)
└── cases/
    └── case1/
        ├── quote.txt    # eval quote
        └── expected.json

outputs/                 # created at runtime (gitignored)
tests/
├── test_normalise.py
├── test_flags.py
└── test_eval_threshold.py

eval.py
README.md
.env.example
requirements.txt
```

---

## Components and Interfaces

### `models.py`

All models use Pydantic v2. Field descriptions double as LLM prompting hints when the model is used with `with_structured_output`.

```python
class BomLine(BaseModel):
    part_number: str
    description: str
    quantity_needed: int
    need_by_date: date

class QuoteLine(BaseModel):
    raw_text: str
    part_number: str | None
    unit_price: float | None
    currency: str
    quantity_offered: int
    moq: int | None
    lead_time_days: int | None
    is_substitute: bool

class Match(BaseModel):
    quote_line: QuoteLine
    bom_line: BomLine | None
    confidence: float          # 0.0 – 1.0
    reason: str

class FlagType(str, Enum):
    MOQ_ABOVE_NEED    = "MOQ_ABOVE_NEED"
    LEAD_TIME_TOO_LONG = "LEAD_TIME_TOO_LONG"
    MISSING_LINE      = "MISSING_LINE"
    SUBSTITUTE_PART   = "SUBSTITUTE_PART"
    PRICE_UNCLEAR     = "PRICE_UNCLEAR"

class Flag(BaseModel):
    type: FlagType
    bom_part_number: str
    message: str

class Proposal(BaseModel):
    matches: list[Match]
    flags: list[Flag]
    summary: str
```

### `config.py`

```python
LINE_MATCH_ACCURACY_THRESHOLD: float = 0.80  # pytest fails below this
DEFAULT_CURRENCY: str = "USD"
DECISIONS_PATH: str = "outputs/decisions.jsonl"
EVAL_RESULTS_PATH: str = "outputs/eval_results.jsonl"
CASES_DIR: str = "data/cases"
```

### `graph.py`

Builds a `StateGraph` over `GraphState`, adds four nodes in sequence, sets `extract_quote` as the entry point, and compiles with an `interrupt_before=["human_approval"]` to pause before the approval node. The compiled graph is a module-level singleton imported by the CLI.

### `cli.py`

Uses Click. The `run` command:

1. Loads `.env` via `python-dotenv`.
2. Parses the BOM CSV into `list[BomLine]`; raises `click.UsageError` on schema or file errors.
3. Reads the quote `.txt`; raises `click.UsageError` on file errors.
4. Builds initial graph state.
5. Streams the graph, handling the interrupt: renders the proposal, loops on user input until `approve` or `reject` is received, then resumes the graph with the decision injected into state.

---

## Node Designs

### Node 1 — `extract_quote`

```python
def extract_quote(state: GraphState) -> GraphState:
    """Call LLM at temperature=0 to extract QuoteLine list from raw text."""
```

- Instantiates `init_chat_model(model=MODEL_NAME, model_provider=MODEL_PROVIDER, temperature=0)`.
- Calls `.with_structured_output(ExtractionResult)` where `ExtractionResult` is a thin wrapper `BaseModel` holding `lines: list[QuoteLine]`.
- Writes `state["quote_lines"]`.

### Node 2 — `match_to_bom`

```python
def match_to_bom(state: GraphState) -> GraphState:
    """Exact-match by normalised part number; LLM fallback for misses."""
```

**Normalisation function** (also unit-tested):

```python
def normalise_part(part: str) -> str:
    return re.sub(r"[\s\-]", "", part).upper()
```

Steps:

1. Build lookup `{normalise_part(b.part_number): b for b in bom_lines}`.
2. For each `QuoteLine`:
   - If `quote_line.part_number` is not None and `normalise_part(ql.part_number)` is in the lookup → exact match, confidence 1.0.
   - Otherwise → pass to LLM with BOM context, ask it to return the best matching `bom_part_number` (or `null`) and a `reason`. Confidence set by LLM (0–1).
3. Writes `state["matches"]`.

### Node 3 — `flag_issues`

```python
def flag_issues(state: GraphState) -> GraphState:
    """Pure Python: derive flags from matches and BOM dates/quantities."""
```

Logic (no LLM):

| Condition | Flag type |
|---|---|
| `match.bom_line is None` | `MISSING_LINE` on `quote_line.part_number` or a sentinel |
| `ql.moq is not None and ql.moq > bom_line.quantity_needed` | `MOQ_ABOVE_NEED` |
| `ql.lead_time_days is not None` and today + lead_time_days > need_by_date | `LEAD_TIME_TOO_LONG` |
| `ql.is_substitute is True` | `SUBSTITUTE_PART` |
| `ql.unit_price is None` | `PRICE_UNCLEAR` |

Builds a plain-language `summary` (counts of matches, flags by type). Writes `state["flags"]` and `state["proposal"]`.

### Node 4 — `human_approval`

```python
def human_approval(state: GraphState) -> GraphState:
    """Render proposal; collect approve/reject; write decisions.jsonl."""
```

The LangGraph interrupt fires **before** this node. The CLI handles rendering and input collection, injects the decision into state via `graph.update_state`, then resumes. The node itself writes the `decisions.jsonl` record.

---

## Correctness Properties

### Property 1: Part-Number Normalisation Idempotence

Applying `normalise_part` twice produces the same result as applying it once: `normalise_part(normalise_part(x)) == normalise_part(x)` for any string `x`.

**Test strategy:** Example-based unit test in `tests/test_normalise.py` with representative inputs (mixed case, hyphens, spaces, already-normalised strings). Property-based generation is not used because the function is a two-step string operation with no branching; a handful of concrete examples provide exhaustive structural coverage.

**Validates: Requirements 4.1**

---

## Data Models

### Core Pydantic v2 Models (`models.py`)

| Model | Key fields | Notes |
|---|---|---|
| `BomLine` | `part_number: str`, `description: str`, `quantity_needed: int`, `need_by_date: date` | Parsed from CSV rows |
| `QuoteLine` | `raw_text: str`, `part_number: str \| None`, `unit_price: float \| None`, `currency: str`, `quantity_offered: int`, `moq: int \| None`, `lead_time_days: int \| None`, `is_substitute: bool` | Extracted by LLM |
| `Match` | `quote_line: QuoteLine`, `bom_line: BomLine \| None`, `confidence: float`, `reason: str` | Confidence in [0,1] |
| `Flag` | `type: FlagType`, `bom_part_number: str`, `message: str` | `FlagType` is a `str` Enum |
| `Proposal` | `matches: list[Match]`, `flags: list[Flag]`, `summary: str` | Final output before approval |

### LangGraph State (`GraphState`, TypedDict)

| Field | Type | Set by |
|---|---|---|
| `bom_lines` | `list[BomLine]` | CLI (before graph entry) |
| `quote_text` | `str` | CLI (before graph entry) |
| `bom_path` | `str` | CLI |
| `quote_path` | `str` | CLI |
| `quote_lines` | `list[QuoteLine]` | `extract_quote` node |
| `matches` | `list[Match]` | `match_to_bom` node |
| `flags` | `list[Flag]` | `flag_issues` node |
| `proposal` | `Proposal \| None` | `flag_issues` node |
| `decision` | `str \| None` | `human_approval` node |
| `decision_reason` | `str \| None` | `human_approval` node |

### `expected.json` Format (Eval Cases)

```json
{
  "matches": [
    {
      "quote_part_number": "ABC-123",
      "bom_part_number": "ABC-123",
      "confidence_min": 0.9,
      "exact": true
    }
  ],
  "flags": [
    {"type": "MOQ_ABOVE_NEED", "bom_part_number": "ABC-123"}
  ]
}
```

The eval script compares predicted matches and flags against these expectations using exact BOM part-number equality for match accuracy and set intersection for flag precision/recall.

---

## Error Handling

| Error condition | Behaviour |
|---|---|
| Missing BOM column | `ValueError` raised in loader; CLI prints message and exits 1 |
| Unreadable file (BOM or quote) | `OSError` raised; CLI catches and exits 1 |
| LLM call failure (network/auth) | Exception propagates; user sees traceback; no partial state written |
| Invalid CLI input at approval | Loop re-prompts; never raises |
| `outputs/` dir missing | Created automatically before writing |

---

## Testing Strategy

| Layer | Test type | Tool | Requires LLM? |
|---|---|---|---|
| `normalise_part` | Unit | pytest | No |
| `flag_issues` node | Unit (pure Python) | pytest | No |
| Eval line-match threshold | Integration-lite | pytest + eval harness | No (uses pre-recorded expected.json) |
| Full graph (extract + match) | Manual / eval.py | eval.py | Yes |

**Why no property-based tests:** The deterministic functions (`normalise_part`, `flag_issues`) are simple conditional mappings over a small, well-specified domain. The interesting complexity is in the LLM calls (non-deterministic) and the graph state machine. Example-based unit tests covering each flag rule and normalisation edge case give complete coverage with no diminishing returns from property generation. Eval.py handles the LLM-dependent accuracy measurement.

---

## Evaluation Metrics

`eval.py` computes per-case and aggregate metrics:

- **Line-match accuracy**: fraction of quote lines where the predicted `bom_part_number` equals the expected `bom_part_number`.
- **Price extraction accuracy**: fraction of quote lines where `unit_price is not None` matches expected `price_present` boolean.
- **Flag precision**: `|predicted ∩ expected| / |predicted|` over (type, bom_part_number) pairs.
- **Flag recall**: `|predicted ∩ expected| / |expected|` over (type, bom_part_number) pairs.
