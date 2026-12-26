"""Shared helpers for loading and validating dashboard evaluation data."""

from __future__ import annotations

import datetime
import json
from pathlib import Path


def load_summary(summary_path: Path) -> dict | None:
    """Load summary JSON, returning None when it does not exist."""
    if not summary_path.exists():
        return None
    with summary_path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_results(results_path: Path) -> list[dict]:
    """Load every JSONL run record from a results file."""
    if not results_path.exists():
        return []
    return [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summary_is_stale(summary: dict | None, results_path: Path) -> bool:
    """Return True when summary data is older than the current results file."""
    if summary is None or not results_path.exists():
        return True

    generated_at = summary.get("generated_at")
    if not isinstance(generated_at, str):
        return True

    try:
        summary_time = datetime.datetime.fromisoformat(
            generated_at.replace("Z", "+00:00")
        )
    except ValueError:
        return True

    results_mtime = datetime.datetime.fromtimestamp(
        results_path.stat().st_mtime,
        tz=datetime.timezone.utc,
    )
    return results_mtime > summary_time
