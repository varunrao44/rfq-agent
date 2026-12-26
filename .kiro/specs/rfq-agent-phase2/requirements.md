# Requirements Document

## Introduction

Phase 2 extends the rfq-agent MVP into a public, reviewer-friendly demo. It adds four capabilities on top of the existing LangGraph workflow, Pydantic models, and CLI without modifying them: a seeded synthetic data generator that produces 60 labelled eval cases; a multi-model evaluation runner with disk caching, cost tracking, and a deterministic failure classifier; a multi-page Streamlit UI with replay and live modes; and Streamlit Community Cloud deployment. The existing hand-labelled cases are preserved as a separate "gold" set and reported independently from the synthetic set.

## Glossary

- **Case Spec**: A machine-readable Python dataclass that records every ground-truth fact for one eval case — which BOM lines appear, which supplier behaviours apply, what the expected matches and flags are.
- **Supplier Behaviour**: One of a fixed set of ways a supplier may respond to a BOM line: exact match, part number variant, substitute, missing, MOQ above need, lead time too long, price-per-lot (100 or 1000), ambiguous price, multi-currency.
- **Difficulty Tier**: A label (easy / medium / hard) controlling how many messy behaviours appear per quote and how much irrelevant prose surrounds the line items.
- **Rendered Quote**: The plain-text `.txt` file produced from a Case Spec by filling deterministic templates, then optionally paraphrasing with an LLM.
- **Paraphrase Guard**: Code that verifies every numeric fact and part number from the spec still appears in the paraphrased text before accepting it.
- **Gold Set**: The 5 hand-labelled cases from Phase 1 (`data/cases/case1/` through `case5/`) used as a trusted accuracy baseline.
- **Synthetic Set**: The 60 programmatically generated cases in `data/synthetic/`.
- **Review Set**: 15 randomly chosen synthetic cases written to `review/needs_human_check.md` for manual spot-check.
- **Response Cache**: A JSON-Lines file keyed by `sha256(model + prompt + input)` that stores every LLM response so reruns cost nothing.
- **Failure Classifier**: Deterministic Python code that compares predicted output to ground truth and assigns one label per error: `wrong_match`, `wrong_price`, `unit_error`, `currency_error`, `missed_flag`, `false_flag`, `hallucinated_line`, `missed_line`.
- **Replay Mode**: Streamlit page behaviour that shows precomputed run results without calling any API.
- **Live Mode**: Streamlit page behaviour, gated behind `ENABLE_LIVE=true`, that runs the agent in real time using a visitor-supplied API key stored only in session state.

## Requirements

### Requirement 11: Synthetic Data Generator

**User Story:** As a developer, I want a seeded, deterministic case generator so that the eval set is reproducible, its ground truth is unambiguous, and I can explain exactly how each case was constructed.

The system must generate 60 labelled eval cases from Case Specs, never from an LLM reading its own output.

#### Acceptance Criteria

11.1 THE generator SHALL be located in `data_gen/` and SHALL expose a CLI entry point `python -m data_gen generate --seed <int> --out data/synthetic/`.

11.2 THE generator SHALL produce 4 distinct BOMs, each with 30–40 lines of realistic electronics parts. Part numbers, descriptions, quantities, and need-by dates SHALL be drawn from a fixed pool of plausible electronics components (resistors, capacitors, ICs, connectors, regulators, MCUs) defined in `data_gen/parts_pool.py`.

11.3 FOR each BOM line in a generated case, THE generator SHALL sample exactly one or more supplier behaviours from the following set: `exact_match`, `pn_variant` (case/hyphen/space/suffix difference), `substitute`, `missing`, `moq_above_need`, `lead_time_too_long`, `price_per_lot` (100 or 1000 unit pricing), `ambiguous_price`, `multi_currency` (INR, USD, or EUR).

11.4 THE generator SHALL produce 20 cases per difficulty tier (easy, medium, hard) for a total of 60 cases. Easy cases SHALL have at most 2 messy behaviours and minimal surrounding prose. Medium cases SHALL have 3–5 messy behaviours and a greeting/signature. Hard cases SHALL have 6+ messy behaviours, long prose, price breaks, and irrelevant paragraphs.

11.5 THE generator SHALL build a `CaseSpec` dataclass for each case before rendering any text. The expected matches and expected flags in `expected.json` SHALL be derived from the `CaseSpec`, never inferred by an LLM.

11.6 THE generator SHALL render each quote from the `CaseSpec` using deterministic string templates. An optional LLM paraphrase pass MAY be applied; IF a paraphrase is applied, the generator SHALL verify that every part number and every numeric fact (prices, quantities, lead times, MOQs) from the spec still appears verbatim in the paraphrased text, and SHALL reject and retry the paraphrase up to 3 times before falling back to the template-rendered text.

11.7 THE generator SHALL write 15 randomly chosen cases (uniform, seeded) to `review/needs_human_check.md` as a formatted Markdown table with columns: case id, tier, BOM part count, behaviours applied, and a one-line quote excerpt.

11.8 THE generator SHALL be fully deterministic for a fixed seed: running `generate` twice with the same seed SHALL produce bit-for-bit identical output files.

11.9 THE existing hand-labelled cases (`data/cases/case1/` through any cases the user creates) SHALL be preserved and SHALL NOT be overwritten or modified by the generator.

### Requirement 12: Multi-Model Evaluation Runner

**User Story:** As a developer, I want to run every eval case against multiple models, cache the responses, and get a single summary file I can commit to the repo so reviewers can see results without an API key.

The system must support running N trials per case per model, with caching and cost tracking.

#### Acceptance Criteria

12.1 THE evaluation runner SHALL be located at `eval_runner.py` and SHALL read a model list from `eval_config.yaml` (fields per model: `name`, `provider`, `cost_per_1k_input_tokens`, `cost_per_1k_output_tokens`).

12.2 THE runner SHALL run each case `N` times per model (default N=3, overridable via `--trials`), calling `extract_quote` and `match_to_bom` nodes directly (no LangGraph interrupt).

12.3 THE runner SHALL cache every model response to `outputs/cache/` keyed by `sha256(model_name + prompt_text + input_text)`. A cached response SHALL be returned immediately without any API call; the cache MAY be invalidated with `--no-cache`.

12.4 FOR each trial run, THE runner SHALL record: `case_id`, `model`, `trial`, `latency_ms`, `input_tokens`, `output_tokens`, `estimated_cost_usd`, and all metric fields.

12.5 THE runner SHALL compute per-case, per-model aggregate metrics: `line_match_accuracy`, `price_extraction_accuracy` (unit-normalised and currency-normalised), `flag_precision`, `flag_recall`, and `all_trials_correct` (True only when every trial for that case produced correct matches and flags).

12.6 THE runner SHALL apply the deterministic failure classifier to every incorrect trial and record the failure label(s) from: `wrong_match`, `wrong_price`, `unit_error`, `currency_error`, `missed_flag`, `false_flag`, `hallucinated_line`, `missed_line`.

12.7 THE runner SHALL write `outputs/results.jsonl` (one record per trial) and `outputs/summary.json` (aggregate metrics per model, broken down by difficulty tier and by gold vs synthetic set).

12.8 `outputs/results.jsonl` and `outputs/summary.json` SHALL be committed to the repository so the Streamlit UI works without any API key.

12.9 A pytest test SHALL fail if the primary model's line-match accuracy on the gold set drops below `GOLD_ACCURACY_THRESHOLD` defined in `eval_config.yaml`.

### Requirement 13: Price Normalisation

**User Story:** As a developer, I want price comparison to be unit-aware and currency-aware so that a price of $15/100 is correctly recognised as $0.15/unit.

The system must normalise extracted prices before comparing them to expected values.

#### Acceptance Criteria

13.1 THE system SHALL implement a `normalise_price(unit_price, currency, raw_text) -> NormalisedPrice` function in `rfq_agent/price_utils.py` that returns a price in a canonical per-unit form.

13.2 IF a quote line contains evidence of per-lot pricing (e.g. "per 100", "/1000", "per thousand"), THE normaliser SHALL divide the stated price by the lot size to produce a per-unit price.

13.3 THE normaliser SHALL convert INR and EUR prices to USD using fixed reference rates defined in `rfq_agent/price_utils.py` (not live exchange rates). The rates SHALL be documented in a comment.

13.4 THE failure classifier SHALL emit `unit_error` when the normalised unit price is correct but the lot multiplier was not applied, and `currency_error` when the numeric value is correct but the currency conversion is wrong.

### Requirement 14: Streamlit UI

**User Story:** As a reviewer, I want to explore the agent's behaviour and results in a browser without installing anything or providing an API key.

The system must provide a multi-page Streamlit app that works in replay mode with no credentials.

#### Acceptance Criteria

14.1 THE Streamlit app SHALL be located at `ui/app.py` and SHALL have four pages: Overview, Try It, Results, and Corrections.

14.2 THE Overview page SHALL display: a one-paragraph explanation of what the agent does, an architecture diagram (Mermaid or static image), and three headline result numbers drawn from `outputs/summary.json`.

14.3 THE Try It page SHALL allow a reviewer to select any bundled case from a dropdown and SHALL display: the BOM table, the raw quote text, the extracted QuoteLines, the matches with confidence scores, the flags, and the assembled Proposal.

14.4 THE default mode on Try It SHALL be REPLAY: results are loaded from `outputs/results.jsonl` with no API call and no cost.

14.5 IF the environment variable `ENABLE_LIVE=true` is set, THE Try It page SHALL show a "Live mode" toggle. WHEN live mode is active, the visitor SHALL be prompted to paste an API key. The key SHALL be stored only in Streamlit session state and SHALL NOT be written to disk, logged, or transmitted anywhere other than the LLM provider API.

14.6 THE Try It page SHALL display an Approve / Reject widget. WHEN the visitor approves or rejects, THE app SHALL append a record to `outputs/decisions.jsonl` with the same schema used by the CLI.

14.7 THE Results page SHALL display: a model comparison table (accuracy, cost per 100 quotes), accuracy broken down by difficulty tier, a failure-type breakdown chart (bar chart of failure label counts), and a drill-down table for failed cases showing expected vs actual side by side.

14.8 THE Corrections page SHALL display the history of approve/reject decisions from `outputs/decisions.jsonl`. In the deployed public demo this page SHALL be read-only. WHEN a dev-mode flag (`DEV_MODE=true`) is set, it SHALL show a button to convert a rejected case into a new eval case file written to `data/cases/`.

14.9 THE Streamlit app SHALL require no API key to render any page in the default (replay) mode.

### Requirement 15: Deployment

**User Story:** As a developer, I want the app deployable on Streamlit Community Cloud with a single click so reviewers can access it without any setup.

The system must be deployable with no secrets in the repository.

#### Acceptance Criteria

15.1 THE repository SHALL contain a `DEPLOY.md` file with step-by-step instructions for deploying to Streamlit Community Cloud, including which secrets to add in the platform UI.

15.2 ALL API keys and sensitive configuration SHALL be supplied exclusively via Streamlit Community Cloud secrets (or environment variables for local runs) and SHALL NOT appear in any committed file.

15.3 THE app SHALL start and render all pages in replay mode with no secrets configured, so a cold deploy with no secrets set still shows results.

15.4 `outputs/summary.json` and `outputs/results.jsonl` SHALL be committed to the repository and SHALL be small enough to load in under 2 seconds on a free-tier Streamlit instance.

### Requirement 16: Updated README and Documentation

**User Story:** As a reviewer visiting the repository, I want to understand what the project does, how it was evaluated, and what the accuracy numbers mean within 5 minutes.

The README must be rewritten for a public audience.

#### Acceptance Criteria

16.1 THE README SHALL begin with a live demo link placeholder, a results table (model, gold accuracy, synthetic accuracy, cost per 100 quotes), and a 3-sentence summary of what the project does and what the numbers mean.

16.2 THE README SHALL contain sections for: architecture, how evaluation works (data generation, metrics, the gold vs synthetic distinction), how to run locally, how to add an eval case, and Limitations.

16.3 THE Limitations section SHALL explicitly state that most eval data is synthetic and that accuracy numbers reflect behaviour on these constructed cases, not real supplier quotes.

### Requirement 17: Phase 2 Tests

**User Story:** As a developer, I want fast, offline tests for all new deterministic logic so that the test suite stays quick and API-key-free.

All new deterministic components must be covered by offline pytest tests.

#### Acceptance Criteria

17.1 THE test suite SHALL include a test verifying that the generator produces identical output for the same seed (determinism test).

17.2 THE test suite SHALL include tests verifying that every part number and every numeric fact in a Case Spec appears in the rendered quote text for a sample of cases.

17.3 THE test suite SHALL include tests for all eight failure classifier labels, using synthetic inputs that force each label without any model call.

17.4 THE test suite SHALL include tests for `normalise_price` covering: exact unit price, per-100 pricing, per-1000 pricing, INR→USD conversion, EUR→USD conversion.

17.5 ALL new tests SHALL run without any API key or network access.
