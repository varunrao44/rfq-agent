"""Tests for dashboard stale-summary detection."""

import datetime
import json

from ui.components.data_loading import summary_is_stale


def test_summary_is_stale_when_results_file_is_newer(tmp_path) -> None:
    summary = {"generated_at": "2026-12-14T15:29:35Z"}
    results_path = tmp_path / "results.jsonl"
    results_path.write_text("", encoding="utf-8")

    newer = datetime.datetime(
        2026, 12, 14, 21, 11, 50, tzinfo=datetime.timezone.utc
    )
    import os

    os.utime(results_path, (newer.timestamp(), newer.timestamp()))

    assert summary_is_stale(summary, results_path)


def test_summary_is_current_when_generated_after_results(tmp_path) -> None:
    summary = {"generated_at": "2026-12-14T21:12:00Z"}
    results_path = tmp_path / "results.jsonl"
    results_path.write_text("", encoding="utf-8")

    older = datetime.datetime(
        2026, 12, 14, 21, 11, 50, tzinfo=datetime.timezone.utc
    )
    import os

    os.utime(results_path, (older.timestamp(), older.timestamp()))

    assert not summary_is_stale(summary, results_path)
