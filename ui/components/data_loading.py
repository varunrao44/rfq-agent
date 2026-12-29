"""Shared helpers for loading and validating dashboard evaluation data."""

from __future__ import annotations

import datetime
import json
from pathlib import Path


def load_summary(summary_path: Path) -> dict | None:
    """Load summary JSON, returning None when it does not exist."""
    if not summary_path.exists():
        return None
    try:
        with summary_path.open(encoding="utf-8") as fh:
            value = json.load(fh)
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def load_results(results_path: Path) -> list[dict]:
    """Load every JSONL run record from a results file."""
    if not results_path.exists():
        return []
    records: list[dict] = []
    try:
        lines = results_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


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
    # Summary timestamps use whole seconds while filesystem mtimes include
    # sub-second precision. Add a short tolerance so a just-written summary is
    # not falsely reported stale.
    return results_mtime > summary_time + datetime.timedelta(seconds=2)
