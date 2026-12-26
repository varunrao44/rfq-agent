"""Tests for Results UI formatting and failure detection."""

from ui.components.metrics_charts import (
    _build_run_rows,
    _is_failed,
    _percentage_value,
)


def test_percentage_value_converts_fraction_to_percent() -> None:
    assert _percentage_value(1.0) == 100.0
    assert _percentage_value(0.5) == 50.0
    assert _percentage_value(None) is None


def test_failure_label_makes_record_failed() -> None:
    assert _is_failed(
        {
            "line_match_accuracy": 1.0,
            "failure_labels": ["missed_flag"],
        }
    )


def test_run_rows_include_every_record_and_failure_labels() -> None:
    rows = _build_run_rows(
        [
            {
                "case_id": "case_hard_008",
                "model": "gemini-3.1-flash-lite",
                "trial": 1,
                "set_type": "synthetic",
                "tier": "hard",
                "line_match_accuracy": 1.0,
                "price_extraction_accuracy": 1.0,
                "flag_precision": 0.6,
                "flag_recall": 0.6,
                "failure_labels": ["missed_flag"],
            }
        ]
    )

    assert len(rows) == 1
    assert rows[0]["Line Match Accuracy"] == 100.0
    assert rows[0]["Failure Labels"] == "missed_flag"
