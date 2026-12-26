# Implementation Plan: rfq-agent Phase 2

## Overview

Phase 2 adds four new subsystems to the existing rfq-agent project without modifying the Phase 1 LangGraph workflow, Pydantic models, or CLI. Tasks are ordered in dependency waves. Waves 0–2 establish foundations; waves 3–5 build the three major features (generator, eval runner, UI) in parallel after their shared foundations exist; waves 6–7 wire everything together and add tests and docs.

## Notes

- Never modify `rfq_agent/models.py`, `rfq_agent/graph.py`, `rfq_agent/nodes/`, `rfq_agent/cli.py`, or any Phase 1 file unless a task explicitly says to extend it.
- All new tests must run offline (no API key, no network).
- Committed output files (`outputs/results.jsonl`, `outputs/summary.json`) must be small enough to load in under 2 seconds on Streamlit free tier.

## Tasks

- [x] 1. Foundations and shared utilities
  - [x] 1.1 Create new directories: `data_gen/`, `data/synthetic/`, `review/`, `ui/`, `ui/pages/`, `ui/components/`, `outputs/cache/`; add `__init__.py` to `data_gen/` and `ui/`; add `.gitkeep` to `outputs/cache/`
    _Requirements: 11.1, 14.1_
  - [x] 1.2 Write `rfq_agent/price_utils.py`: define `NormalisedPrice` Pydantic model; implement `normalise_price(unit_price, currency, raw_text) -> NormalisedPrice | None` with fixed FX rates (USD, EUR, INR) documented in a comment, and lot-size detection via regex for `/100`, `per 100`, `/1000`, `per thousand`, `per 1k`
    _Requirements: 13.1, 13.2, 13.3_
  - [x] 1.3 Write `rfq_agent/failure_classifier.py`: implement `classify_failures(predicted_matches, predicted_flags, expected_dict, spec=None) -> list[str]` covering all eight labels: `wrong_match`, `missed_line`, `hallucinated_line`, `wrong_price`, `unit_error`, `currency_error`, `missed_flag`, `false_flag`
    _Requirements: 12.6, 13.4_
  - [x] 1.4 Write `eval_config.yaml` with: `primary_model`, `gold_accuracy_threshold: 0.80`, `default_trials: 3`, and a `models:` list with at least `gemini-2.0-flash` and `gemini-1.5-flash` entries, each with `name`, `provider`, `cost_per_1k_input_tokens`, `cost_per_1k_output_tokens`
    _Requirements: 12.1, 12.9_

- [x] 2. Data generator — core models and parts pool
  - [x] 2.1 Write `data_gen/parts_pool.py`: define a module-level list of ~150 electronics parts as dataclasses or dicts, covering resistors, capacitors, ICs, connectors, regulators, MCUs, MOSFETs. Each entry has `part_number`, `description`, `typical_unit_price_usd`, `typical_lead_time_days`, `typical_moq`
    _Requirements: 11.2_
  - [x] 2.2 Write `data_gen/behaviours.py`: define `SupplierBehaviour` str Enum with all nine values; implement one `apply(bom_line_spec, rng) -> SupplierLineSpec` function per behaviour that mutates part numbers or pricing deterministically using the provided `random.Random` instance
    _Requirements: 11.3_
  - [x] 2.3 Write `data_gen/spec_builder.py`: define `BomLineSpec`, `SupplierLineSpec`, and `CaseSpec` dataclasses; implement `build_case(tier, bom_lines, rng) -> CaseSpec` that selects behaviours per tier (easy ≤2, medium 3–5, hard ≥6), applies them, and computes `expected_matches` and `expected_flags` from the spec (never from an LLM)
    _Requirements: 11.4, 11.5_

- [x] 3. Data generator — rendering and writing
  - [x] 3.1 Write `data_gen/renderer.py`: implement `render_quote(spec: CaseSpec) -> str` using three string-template sets (easy, medium, hard) that produce a plain-text quote with all spec facts; no LLM call in this module
    _Requirements: 11.6_
  - [x] 3.2 Write `data_gen/paraphrase_guard.py`: implement `paraphrase_with_guard(quote_text, spec, model_name, max_retries=3) -> str`; after each LLM paraphrase verify that every `quoted_part_number` and every numeric fact from the spec appears in the output; fall back to original text if all retries fail
    _Requirements: 11.6_
  - [x] 3.3 Write `data_gen/writer.py`: implement `write_case(case: CaseSpec, quote_text: str, out_dir: Path)` that creates the case directory, writes `bom.csv`, `quote.txt`, and `expected.json` (derived from spec ground truth); implement `write_review_markdown(sampled_cases: list[CaseSpec], path: Path)` that writes `review/needs_human_check.md` as a Markdown table
    _Requirements: 11.5, 11.7_
  - [x] 3.4 Write `data_gen/__main__.py`: implement `python -m data_gen generate --seed <int> --out <dir> [--paraphrase] [--model <name>]`; generate 4 BOMs × 20 cases per tier = 60 cases total; sample 15 for the review file; ensure the existing `data/cases/` directory is never touched
    _Requirements: 11.1, 11.8, 11.9_

- [x] 4. Multi-model evaluation runner
  - [x] 4.1 Write the response cache module (can be a class or functions at the top of `eval_runner.py`): cache read/write keyed by `sha256(model_name + prompt_text + input_text)` to `outputs/cache/<hash>.json`; support `--no-cache` flag to bypass
    _Requirements: 12.3_
  - [x] 4.2 Write `eval_runner.py` main loop: load `eval_config.yaml`; for each case × model × trial, build `GraphState`, call `extract_quote` → `match_to_bom` → `flag_issues` directly; record latency, token counts (from `AIMessage.usage_metadata` where available, else -1), and estimated cost; use the cache; write each `TrialRecord` to `outputs/results.jsonl`
    _Requirements: 12.2, 12.4, 12.7, 12.8_
  - [x] 4.3 Wire `classify_failures` and price normalisation into the eval runner loop: for each trial compute all metrics including `price_extraction_accuracy` (unit-normalised and currency-normalised), `flag_precision`, `flag_recall`, `all_trials_correct`; populate `failure_labels`
    _Requirements: 12.5, 12.6_
  - [x] 4.4 Write the aggregation step in `eval_runner.py`: after all trials complete, produce `outputs/summary.json` with per-model breakdowns by gold vs synthetic and by tier
    _Requirements: 12.7, 12.8_
  - [x] 4.5 Extend `tests/test_eval_threshold.py` to additionally read `outputs/summary.json` and assert the primary model's gold `line_match_accuracy` ≥ `gold_accuracy_threshold` from `eval_config.yaml`; skip gracefully if `summary.json` does not yet exist
    _Requirements: 12.9_

- [x] 5. Streamlit UI
  - [x] 5.1 Write `ui/components/proposal_view.py`: `render_proposal(proposal_dict)` that displays matches as a `st.dataframe` (with confidence colour coding: amber < 0.7, red < 0.5) and flags as `st.warning` / `st.error` callouts; also renders the summary string
    _Requirements: 14.3_
  - [x] 5.2 Write `ui/components/metrics_charts.py`: `model_comparison_table(summary)`, `accuracy_by_tier_chart(summary)`, `failure_type_chart(summary)`, `failed_cases_drilldown(results)` — all using Streamlit + Altair; functions accept the parsed `summary.json` dict and `results.jsonl` records
    _Requirements: 14.7_
  - [x] 5.3 Write `ui/pages/1_overview.py`: one-paragraph description; architecture diagram as a static Mermaid code block rendered via `st.markdown`; three headline numbers (`line_match_accuracy` on gold, on synthetic, cost per 100 quotes) loaded from `outputs/summary.json`; degrade gracefully if file is missing
    _Requirements: 14.2, 15.3_
  - [x] 5.4 Write `ui/pages/2_try_it.py`: case dropdown populated from `data/synthetic/` and `data/cases/`; REPLAY mode loads the matching record from `outputs/results.jsonl` and calls `render_proposal`; Approve/Reject widget appends to `outputs/decisions.jsonl`; LIVE mode toggle shown only when `ENABLE_LIVE=true`; live mode prompts for API key stored in `st.session_state` only
    _Requirements: 14.3, 14.4, 14.5, 14.6_
  - [x] 5.5 Write `ui/pages/3_results.py`: model comparison table; accuracy by tier chart; failure-type bar chart; failed cases drill-down expander per case; all data from `outputs/summary.json` and `outputs/results.jsonl`
    _Requirements: 14.7_
  - [x] 5.6 Write `ui/pages/4_corrections.py`: list decisions from `outputs/decisions.jsonl` as a table; read-only by default; when `DEV_MODE=true` show a button per rejected decision that writes a new eval case directory to `data/cases/`
    _Requirements: 14.8_
  - [x] 5.7 Write `ui/app.py`: Streamlit entry point; set page config (title, icon, layout); import and render the page router using `st.navigation` or `st.sidebar.radio`
    _Requirements: 14.1, 14.9_

- [x] 6. Deployment and configuration
  - [x] 6.1 Add new dependencies to `requirements.txt`: `streamlit`, `altair`, `pyyaml`; pin to actual available versions; keep existing pins unchanged
    _Requirements: 15.1_
  - [x] 6.2 Write `DEPLOY.md`: step-by-step Streamlit Community Cloud deployment instructions; list which secrets to add (`MODEL_NAME`, `MODEL_PROVIDER`, `GOOGLE_API_KEY` or equivalent); note that the app works without any secrets in replay mode; include the `ENABLE_LIVE` and `DEV_MODE` flag explanations
    _Requirements: 15.1, 15.2, 15.3_
  - [x] 6.3 Add `outputs/cache/` to `.gitignore`; ensure `outputs/results.jsonl` and `outputs/summary.json` are NOT in `.gitignore` (they must be committed)
    _Requirements: 12.8, 15.4_
  - [x] 6.4 Run `python -m data_gen generate --seed 42 --out data/synthetic/` to populate `data/synthetic/` with 60 cases; commit the generated files; run the eval runner against the gold set only to produce initial `outputs/results.jsonl` and `outputs/summary.json` stub files
    _Requirements: 12.8, 15.4_

- [x] 7. Tests and documentation
  - [x] 7.1 Write `tests/test_generator.py`: test determinism (run twice with seed=42, compare output); test spec fact coverage (parametrised over a 5-case sample — assert every part number and numeric fact in spec appears in rendered quote); no LLM or network
    _Requirements: 17.1, 17.2_
  - [x] 7.2 Write `tests/test_failure_classifier.py`: one test per label (8 tests total) using hand-crafted predicted/expected pairs that force each label; no LLM or network
    _Requirements: 17.3_
  - [x] 7.3 Write `tests/test_price_utils.py`: test `normalise_price` for exact unit price, per-100, per-1000, INR→USD, EUR→USD; no LLM or network
    _Requirements: 17.4, 17.5_
  - [x] 7.4 Rewrite `README.md`: add live demo link placeholder at top; results table (model, gold accuracy, synthetic accuracy, cost per 100 quotes); 3-sentence summary; then sections for architecture, evaluation methodology (data generation, gold vs synthetic, metrics), how to run locally, how to add an eval case, Limitations (synthetic data caveat)
    _Requirements: 16.1, 16.2, 16.3_

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3", "1.4"] },
    { "id": 1, "tasks": ["2.1", "2.2", "2.3"] },
    { "id": 2, "tasks": ["3.1", "3.2", "3.3", "3.4"] },
    { "id": 3, "tasks": ["4.1", "4.2", "5.1", "5.2", "5.3"] },
    { "id": 4, "tasks": ["4.3", "4.4", "5.4", "5.5", "5.6", "5.7"] },
    { "id": 5, "tasks": ["4.5", "6.1", "6.2", "6.3"] },
    { "id": 6, "tasks": ["6.4"] },
    { "id": 7, "tasks": ["7.1", "7.2", "7.3", "7.4"] }
  ]
}
```
