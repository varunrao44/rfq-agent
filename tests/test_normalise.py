"""Unit tests for the normalise_part function. No LLM calls required."""

import pytest

from rfq_agent.nodes.match_to_bom import normalise_part


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("abc-123", "ABC123"),          # lowercase input
        ("Abc-XyZ", "ABCXYZ"),          # mixed case
        ("ABC---123", "ABC123"),         # hyphens only
        ("ABC 123", "ABC123"),           # spaces only
        ("abc - 123", "ABC123"),         # hyphens and spaces combined
        ("ABC123", "ABC123"),            # already-normalised input (idempotence)
    ],
)
def test_normalise_part_parametrized(raw: str, expected: str) -> None:
    assert normalise_part(raw) == expected


def test_normalise_part_empty_string() -> None:
    assert normalise_part("") == ""


def test_normalise_part_idempotent() -> None:
    for value in ["abc-123", "Abc - XyZ", "ABC123", "  hello - world  "]:
        assert normalise_part(normalise_part(value)) == normalise_part(value)
