"""File loading utilities for BOM CSV and quote text files."""

from __future__ import annotations

import csv
import datetime

from rfq_agent.models import BomLine

_REQUIRED_COLUMNS = {"part_number", "description", "quantity_needed", "need_by_date"}


def load_bom(path: str) -> list[BomLine]:
    """Parse a BOM CSV file and return a list of BomLine objects.

    Raises:
        OSError: If the file cannot be opened or read.
        ValueError: If any required column is missing from the header row.
    """
    try:
        file = open(path, newline="", encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Cannot open BOM file '{path}': {exc.strerror}") from exc

    with file:
        reader = csv.DictReader(file)

        # DictReader populates fieldnames on first access; force that here.
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError(
                f"BOM file '{path}' appears to be empty — no header row found."
            )

        missing = _REQUIRED_COLUMNS - set(fieldnames)
        if missing:
            raise ValueError(
                f"BOM file '{path}' is missing required column(s): "
                + ", ".join(sorted(missing))
            )

        rows: list[BomLine] = []
        for row in reader:
            rows.append(
                BomLine(
                    part_number=row["part_number"],
                    description=row["description"],
                    quantity_needed=int(row["quantity_needed"]),
                    need_by_date=datetime.date.fromisoformat(row["need_by_date"]),
                )
            )

    return rows


def load_quote(path: str) -> str:
    """Read a supplier quote ``.txt`` file and return its contents as a string.

    Raises:
        OSError: If the file cannot be opened or read.
        OSError: If the file is empty (zero-length content after stripping).
    """
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        raise OSError(f"Cannot open quote file '{path}': {exc.strerror}") from exc

    if not text.strip():
        raise OSError(f"Quote file '{path}' is empty — no content to process.")

    return text
