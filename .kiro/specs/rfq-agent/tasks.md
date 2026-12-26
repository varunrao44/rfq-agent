# Implementation Plan: rfq-agent

## Overview

Build the rfq-agent MVP: a four-node LangGraph pipeline that extracts structured data from a messy supplier quote, matches it to a BOM, flags procurement problems, and collects a human approval decision. Tasks are ordered in dependency waves; waves 0–2 establish the scaffold and models before any node code is written.

## Notes

- All tasks producing source files must include type hints and short docstrings.
- No API keys may appear in source files; always read from `.env` via `python-dotenv`.
- Unit tests in waves 5–6 must run offline with no LLM calls.

## Tasks

- [x] 1. Project scaffold and configuration
  - [x] 1.1 Create the directory tree: `rfq_agent/`, `rfq_agent/nodes/`, `data/quotes/`, `data/cases/case1/`, `outputs/`, `tests/`
    _Requirements: 10.1, 10.2, 10.6_
  - [x] 1.2 Write `requirements.txt` with pinned versions for `pydantic>=2.0`, `langchain`, `langgraph`, `langchain-core`, `python-dotenv`, `click`, `pytest`
    _Requirements: 10.1, 10.3, 10.4, 10.5_
  - [x] 1.3 Write `.env.example` listing `MODEL_NAME`, `MODEL_PROVIDER`, and any provider-specific API key variable (e.g. `OPENAI_API_KEY`) without values
    _Requirements: 7.3, 10.2_
  - [x] 1.4 Write `rfq_agent/config.py` with `LINE_MATCH_ACCURACY_THRESHOLD = 0.80`, `DECISIONS_PATH`, `EVAL_RESULTS_PATH`, `CASES_DIR` constants
    _Requirements: 9.3_
  - [x] 1.5 Add a `.gitignore` entry for `outputs/`, `.env`, and `__pycache__`
    _Requirements: 7.3_

- [x] 2. Data models
  - [x] 2.1 Write `rfq_agent/models.py` with Pydantic v2 models: `BomLine`, `QuoteLine`, `FlagType` (Enum), `Flag`, `Match`, `Proposal`, and `ExtractionResult` (wrapper for `list[QuoteLine]`)
    _Requirements: 3.3, 10.3_
  - [x] 2.2 Write `rfq_agent/graph.py` defining `GraphState` as a `TypedDict` with all state fields: `bom_lines`, `quote_text`, `bom_path`, `quote_path`, `quote_lines`, `matches`, `flags`, `proposal`, `decision`, `decision_reason`
    _Requirements: 10.5_

- [x] 3. BOM and quote loading utilities
  - [x] 3.1 Write a `load_bom(path: str) -> list[BomLine]` function in `rfq_agent/cli.py` (or a `loaders.py` module) that parses the CSV and raises `ValueError` for missing columns or `OSError` for unreadable files
    _Requirements: 1.1, 1.2, 1.3_
  - [x] 3.2 Write a `load_quote(path: str) -> str` function that reads the `.txt` file and raises `OSError` for unreadable or empty files
    _Requirements: 2.1, 2.2_

- [x] 4. Graph nodes
  - [x] 4.1 Write `rfq_agent/nodes/extract_quote.py` implementing the `extract_quote(state)` node: instantiate `init_chat_model` from env vars, call `with_structured_output(ExtractionResult)` at temperature 0, write `state["quote_lines"]`
    _Requirements: 3.1, 3.2, 3.3_
  - [x] 4.2 Write the `normalise_part(part: str) -> str` helper (strip spaces and hyphens, uppercase) and export it from `rfq_agent/nodes/match_to_bom.py`
    _Requirements: 4.1_
  - [x] 4.3 Write `rfq_agent/nodes/match_to_bom.py` implementing the `match_to_bom(state)` node: exact match first, LLM fallback for misses, write `state["matches"]`
    _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_
  - [x] 4.4 Write `rfq_agent/nodes/flag_issues.py` implementing the pure-Python `flag_issues(state)` node covering all five flag types, assemble `Proposal` with summary, write `state["flags"]` and `state["proposal"]`
    _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 6.1_
  - [x] 4.5 Write `rfq_agent/nodes/human_approval.py` implementing the `human_approval(state)` node: write the decision and reason to `outputs/decisions.jsonl` with timestamp, bom_path, quote_path
    _Requirements: 6.5, 6.6_

- [x] 5. Graph wiring and CLI
  - [x] 5.1 Complete `rfq_agent/graph.py`: build `StateGraph`, add four nodes in order, set entry point to `extract_quote`, compile with `interrupt_before=["human_approval"]`, expose a `compiled_graph` module-level object
    _Requirements: 10.5_
  - [x] 5.2 Write `rfq_agent/cli.py` with a Click `run` command accepting `--bom` and `--quote` paths: load `.env`, call loaders, build initial state, stream the graph, handle the interrupt (render proposal, loop on `approve`/`reject` input, resume graph)
    _Requirements: 6.2, 6.3, 6.4, 7.1, 7.2, 7.3_
  - [x] 5.3 Write `rfq_agent/__main__.py` delegating to the Click app so `python -m rfq_agent` works
    _Requirements: 7.1_

- [x] 6. Sample data
  - [x] 6.1 Write `data/bom.csv` with at least four BOM lines covering varied part numbers (some with hyphens/spaces), quantities, and need-by dates
    _Requirements: 1.1_
  - [x] 6.2 Write `data/quotes/case1.txt` as a messy email-style quote referencing the BOM parts with intentional formatting inconsistencies (mixed capitalisation, varied separators), one missing line, one MOQ issue, and one substitute part
    _Requirements: 2.1_
  - [x] 6.3 Write `data/cases/case1/quote.txt` (can be identical to or derived from `data/quotes/case1.txt`) and `data/cases/case1/expected.json` with correct matches and expected flags for case 1
    _Requirements: 8.4_

- [x] 7. Evaluation script
  - [x] 7.1 Write `eval.py` that iterates over `data/cases/*/`, runs the extraction and matching nodes (without the approval interrupt) against each `quote.txt`, compares to `expected.json`, computes line-match accuracy, price extraction accuracy, flag precision and recall per case and in aggregate, prints a summary table, and appends a JSON record per case to `outputs/eval_results.jsonl`
    _Requirements: 8.1, 8.2, 8.3_

- [x] 8. Unit tests
  - [x] 8.1 Write `tests/test_normalise.py` with at least six pytest cases for `normalise_part`: lowercase, mixed case, hyphens only, spaces only, hyphens and spaces combined, already-normalised input
    _Requirements: 9.1_
  - [x] 8.2 Write `tests/test_flags.py` with one pytest test per flag type (five total) exercising `flag_issues` logic directly with mock `Match` and `BomLine` objects; no LLM or network calls
    _Requirements: 9.2_
  - [x] 8.3 Write `tests/test_eval_threshold.py` with a pytest test that runs `eval.py` logic against the labelled case(s) and fails if line-match accuracy is below `LINE_MATCH_ACCURACY_THRESHOLD`; uses pre-recorded expected.json, no live LLM call
    _Requirements: 9.3, 9.4_

- [x] 9. Documentation
  - [x] 9.1 Write `README.md` covering: prerequisites, installation (`pip install -r requirements.txt`), environment setup (`.env` from `.env.example`), running a quote (`python -m rfq_agent run --bom ... --quote ...`), running eval (`python eval.py`), running tests (`pytest`), `expected.json` format documentation, and steps to add a new eval case
    _Requirements: 8.5_

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3", "1.4", "1.5"] },
    { "id": 1, "tasks": ["2.1", "2.2"] },
    { "id": 2, "tasks": ["3.1", "3.2"] },
    { "id": 3, "tasks": ["4.1", "4.2", "4.3", "4.4", "4.5"] },
    { "id": 4, "tasks": ["5.1", "5.2", "5.3", "6.1", "6.2", "6.3"] },
    { "id": 5, "tasks": ["7.1", "8.1", "8.2", "8.3"] },
    { "id": 6, "tasks": ["9.1"] }
  ]
}
```
