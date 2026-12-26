"""Configuration constants for rfq-agent."""

LINE_MATCH_ACCURACY_THRESHOLD: float = 0.80
"""Minimum fraction of BOM lines that must be matched for an eval case to pass."""

DEFAULT_CURRENCY: str = "USD"
"""Currency assumed when a quote line omits a currency symbol."""

DECISIONS_PATH: str = "outputs/decisions.jsonl"
"""Path to the append-only JSONL file where human approval decisions are recorded."""

EVAL_RESULTS_PATH: str = "outputs/eval_results.jsonl"
"""Path to the append-only JSONL file where eval run results are recorded."""

CASES_DIR: str = "data/cases"
"""Root directory that contains numbered eval case sub-directories."""
