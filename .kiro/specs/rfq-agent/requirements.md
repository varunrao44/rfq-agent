# Requirements Document

## Introduction

The rfq-agent MVP is a command-line Python tool that helps a buyer compare a supplier's quote against a Bill of Materials (BOM). The tool extracts structured data from a messy plain-text quote, matches each quoted line to a BOM line, flags procurement problems, and presents a human-readable proposal for manual approval or rejection. No change is ever applied automatically; the human is always in the decision loop.

## Glossary

- **BOM (Bill of Materials)**: A CSV file listing parts a buyer needs, with columns `part_number`, `description`, `quantity_needed`, and `need_by_date`.
- **Quote**: A plain-text file (`.txt`) containing a supplier's response, often formatted as an email with inconsistent spacing, punctuation, and part-number notation.
- **BomLine**: A single row in the BOM CSV, representing one required part.
- **QuoteLine**: One extracted line from the supplier quote representing a single offered item.
- **Match**: A pairing of a QuoteLine to a BomLine, with a confidence score and reasoning.
- **Flag**: A detected procurement problem associated with a BOM part number.
- **Proposal**: The complete output of the agent run: all matches, all flags, and a plain-language summary.
- **Decision**: The human's approve or reject verdict, optionally accompanied by a reason string, saved to `outputs/decisions.jsonl`.
- **Exact Match**: A part-number match where both sides are equal after normalising to uppercase with all spaces and hyphens removed.
- **LLM Fallback Match**: A match attempted by the language model when exact matching fails.
- **MOQ**: Minimum Order Quantity specified by the supplier.
- **Lead Time**: The number of days the supplier requires to deliver after order placement.
- **Substitute Part**: A part offered by the supplier that is not identical to the requested part number.

## Requirements

### Requirement 1: BOM Ingestion

**User Story:** As a buyer, I want the agent to read my BOM CSV so that it has the full list of parts and quantities to compare against the quote.

The agent must be able to read a buyer's BOM from a structured CSV file.

#### Acceptance Criteria

1.1 THE rfq-agent SHALL parse a CSV file into a list of `BomLine` objects where each row contains `part_number`, `description`, `quantity_needed`, and `need_by_date`.

1.2 IF the BOM CSV file is missing any required column (`part_number`, `description`, `quantity_needed`, `need_by_date`), THEN THE rfq-agent SHALL raise a descriptive error and halt before attempting any LLM call.

1.3 IF the BOM CSV file cannot be opened or is not valid CSV, THEN THE rfq-agent SHALL raise a descriptive error and halt.

### Requirement 2: Quote Ingestion

**User Story:** As a buyer, I want to supply a plain-text quote file so that the agent can process it without requiring a structured format from the supplier.

The agent must be able to read a supplier quote from a plain-text file.

#### Acceptance Criteria

2.1 THE rfq-agent SHALL read the quote from a `.txt` file and pass the entire raw text to the extraction node.

2.2 IF the quote `.txt` file cannot be opened or is empty, THEN THE rfq-agent SHALL raise a descriptive error and halt before invoking the LLM.

### Requirement 3: Quote Extraction

**User Story:** As a buyer, I want the agent to extract structured line items from a messy quote so that pricing and delivery details are machine-readable.

The agent must extract structured line items from the raw quote text using an LLM.

#### Acceptance Criteria

3.1 WHEN the quote text is provided to the extraction node, THE rfq-agent SHALL invoke the LLM with temperature 0 and structured output to produce a list of `QuoteLine` objects.

3.2 THE rfq-agent SHALL use `init_chat_model` from LangChain, reading the model name from the `MODEL_NAME` environment variable and the provider from `MODEL_PROVIDER`.

3.3 THE rfq-agent SHALL use `with_structured_output` to enforce the `QuoteLine` schema, with fields: `raw_text`, `part_number` (nullable), `unit_price`, `currency`, `quantity_offered`, `moq` (nullable), `lead_time_days` (nullable), and `is_substitute` (bool).

3.4 IF the LLM cannot extract a `unit_price` from a quote line, THEN THE rfq-agent SHALL set `unit_price` to `None` and raise a `PRICE_UNCLEAR` flag for that line.

### Requirement 4: BOM Matching

**User Story:** As a buyer, I want each quoted item linked to the correct BOM line so that I can see which parts are covered and which are missing.

The agent must match each extracted QuoteLine to a BomLine.

#### Acceptance Criteria

4.1 WHEN matching a `QuoteLine` to the BOM, THE rfq-agent SHALL first attempt an exact match by normalising both part numbers to uppercase with all spaces and hyphens removed.

4.2 WHEN an exact part-number match is found, THE rfq-agent SHALL record a `Match` with `confidence` of `1.0` and a `reason` stating "exact part number match".

4.3 WHEN no exact match is found for a `QuoteLine`, THE rfq-agent SHALL invoke the LLM to attempt a fuzzy match against all BOM part descriptions and part numbers, recording the LLM's reasoning in the `reason` field.

4.4 WHEN the LLM finds no suitable BOM match for a `QuoteLine`, THE rfq-agent SHALL record a `Match` with `bom_line` set to `None` and raise a `MISSING_LINE` flag.

4.5 THE rfq-agent SHALL record every `Match` with a `confidence` value between 0.0 and 1.0 inclusive, and a non-empty `reason` string.

### Requirement 5: Flag Detection

**User Story:** As a buyer, I want the agent to automatically highlight procurement problems so that I don't have to manually check every line before approving.

The agent must deterministically detect procurement problems from matches and BOM data without any LLM call.

#### Acceptance Criteria

5.1 WHEN a `QuoteLine` has an `moq` greater than the corresponding `BomLine.quantity_needed`, THE rfq-agent SHALL raise a `MOQ_ABOVE_NEED` flag for that BOM part number.

5.2 WHEN a `QuoteLine` has a `lead_time_days` such that the delivery date would fall after the `BomLine.need_by_date`, THE rfq-agent SHALL raise a `LEAD_TIME_TOO_LONG` flag for that BOM part number.

5.3 WHEN a `BomLine` has no corresponding `QuoteLine` match (i.e. the match's `bom_line` is `None` after the matching phase), THE rfq-agent SHALL raise a `MISSING_LINE` flag for that BOM part number.

5.4 WHEN a `QuoteLine` has `is_substitute` set to `True`, THE rfq-agent SHALL raise a `SUBSTITUTE_PART` flag for the associated BOM part number.

5.5 WHEN a `QuoteLine` has `unit_price` set to `None`, THE rfq-agent SHALL raise a `PRICE_UNCLEAR` flag for the associated BOM part number.

5.6 THE flag detection node SHALL be implemented in pure Python with no LLM call.

### Requirement 6: Proposal Assembly and Human Approval

**User Story:** As a buyer, I want to review a complete proposal and explicitly approve or reject it so that no procurement action happens without my sign-off.

The agent must present a complete proposal to the human and record their decision.

#### Acceptance Criteria

6.1 WHEN all matches and flags are computed, THE rfq-agent SHALL assemble a `Proposal` containing the full list of `Match` objects, the full list of `Flag` objects, and a plain-language `summary` string.

6.2 WHEN the `Proposal` is ready, THE rfq-agent SHALL interrupt the LangGraph workflow and display the proposal in the terminal in a human-readable format.

6.3 WHILE awaiting human input, THE rfq-agent SHALL accept only `approve` or `reject` as valid commands, optionally followed by a reason string.

6.4 WHEN the human enters an invalid response, THE rfq-agent SHALL re-prompt until a valid `approve` or `reject` response is received.

6.5 WHEN the human approves or rejects, THE rfq-agent SHALL append a JSON record containing the decision, optional reason, timestamp, BOM filename, and quote filename to `outputs/decisions.jsonl`.

6.6 THE rfq-agent SHALL NEVER automatically apply any change to the BOM or any external system; the proposal is advisory only.

### Requirement 7: CLI Interface

**User Story:** As a buyer, I want a simple command-line entry point so that I can run the agent without writing any Python code.

The agent must be invokable from the command line with explicit file arguments.

#### Acceptance Criteria

7.1 THE rfq-agent SHALL be runnable via `python -m rfq_agent run --bom <path> --quote <path>`.

7.2 IF the `--bom` or `--quote` arguments are missing, THEN THE rfq-agent SHALL print a usage message and exit with a non-zero code.

7.3 THE rfq-agent SHALL read all secrets and configuration (including `MODEL_NAME` and `MODEL_PROVIDER`) from a `.env` file via `python-dotenv`, and SHALL NOT hardcode any API key or model name in source files.

### Requirement 8: Evaluation Harness

**User Story:** As a developer, I want an evaluation script with labelled test cases so that I can measure and track the agent's extraction and matching accuracy.

The project must include an evaluation script and at least one labelled test case.

#### Acceptance Criteria

8.1 THE rfq-agent SHALL provide an `eval.py` script that reads test cases from `data/cases/`, where each case contains a quote `.txt` file and an `expected.json` file specifying expected matches and expected flags.

8.2 WHEN `eval.py` is run, THE rfq-agent SHALL compute and print: line-match accuracy, price extraction accuracy, flag precision, and flag recall across all labelled cases.

8.3 WHEN `eval.py` is run, THE rfq-agent SHALL write one JSON record per case to `outputs/eval_results.jsonl`.

8.4 THE rfq-agent SHALL provide exactly one complete, hand-labelled example case (`data/cases/case1/`) with a quote `.txt` and an `expected.json` that follows the documented format.

8.5 THE rfq-agent SHALL provide a `README.md` section explaining the `expected.json` format and the steps to add a new eval case.

### Requirement 9: Unit Tests

**User Story:** As a developer, I want fast, offline unit tests for all deterministic logic so that I can run the test suite without an API key.

The project must include unit tests for all deterministic logic.

#### Acceptance Criteria

9.1 THE rfq-agent SHALL provide pytest unit tests covering part-number normalisation logic that run without any LLM call or network access.

9.2 THE rfq-agent SHALL provide pytest unit tests covering all five flag-detection rules (MOQ_ABOVE_NEED, LEAD_TIME_TOO_LONG, MISSING_LINE, SUBSTITUTE_PART, PRICE_UNCLEAR) that run without any LLM call.

9.3 THE rfq-agent SHALL provide a pytest test that fails when line-match accuracy on the labelled eval cases drops below a threshold defined in `config.py`.

9.4 THE rfq-agent SHALL NOT require any API key or live model to run the unit tests for deterministic components.

### Requirement 10: Project Configuration and Dependencies

**User Story:** As a developer, I want pinned dependencies and a documented environment setup so that the project is reproducible without any secrets in source control.

The project must be reproducible with pinned dependencies and no secrets in source control.

#### Acceptance Criteria

10.1 THE rfq-agent SHALL provide a `requirements.txt` with all dependencies pinned to specific versions.

10.2 THE rfq-agent SHALL provide a `.env.example` file listing all required environment variables without actual secret values.

10.3 THE rfq-agent SHALL use Pydantic v2 for all data models.

10.4 THE rfq-agent SHALL use LangChain only for the chat-model wrapper (`init_chat_model`) and structured output (`with_structured_output`).

10.5 THE rfq-agent SHALL use LangGraph for the four-node linear workflow with a human approval interrupt.

10.6 THE rfq-agent SHALL require Python 3.11 or higher.
