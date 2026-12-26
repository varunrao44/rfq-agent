"""Pydantic v2 data models for rfq-agent."""

from __future__ import annotations

import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class BomLine(BaseModel):
    """A single row from the buyer's Bill of Materials CSV."""

    part_number: str = Field(description="Manufacturer or internal part number.")
    description: str = Field(description="Human-readable part description.")
    quantity_needed: int = Field(description="Number of units the buyer requires.")
    need_by_date: datetime.date = Field(
        description="Latest acceptable delivery date for this part."
    )


class QuoteLine(BaseModel):
    """One line item extracted from the supplier's raw quote text."""

    raw_text: str = Field(description="The verbatim line from the supplier quote.")
    part_number: Optional[str] = Field(
        default=None,
        description="Supplier's part number; None if the LLM could not extract one.",
    )
    unit_price: Optional[float] = Field(
        default=None,
        description="Price per unit in the stated currency; None triggers a PRICE_UNCLEAR flag.",
    )
    currency: str = Field(
        default="USD",
        description="ISO 4217 currency code for unit_price.",
    )
    quantity_offered: int = Field(
        description="Number of units the supplier is offering."
    )
    moq: Optional[int] = Field(
        default=None,
        description="Minimum Order Quantity required by the supplier; None if not stated.",
    )
    lead_time_days: Optional[int] = Field(
        default=None,
        description="Calendar days from order placement to delivery; None if not stated.",
    )
    is_substitute: bool = Field(
        default=False,
        description="True when the supplier offers a part not identical to the requested part number.",
    )


class Match(BaseModel):
    """A pairing of a QuoteLine to a BomLine, with confidence and reasoning."""

    quote_line: QuoteLine = Field(description="The extracted supplier line item.")
    bom_line: Optional[BomLine] = Field(
        default=None,
        description="The matched BOM line, or None when no match was found.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Match confidence between 0.0 (no match) and 1.0 (exact match).",
    )
    reason: str = Field(
        description="Human-readable explanation of why this match was made."
    )


class FlagType(str, Enum):
    """Enumeration of procurement problem categories."""

    MOQ_ABOVE_NEED = "MOQ_ABOVE_NEED"
    """Supplier's minimum order quantity exceeds the buyer's required quantity."""

    LEAD_TIME_TOO_LONG = "LEAD_TIME_TOO_LONG"
    """Delivery would arrive after the BOM need-by date."""

    MISSING_LINE = "MISSING_LINE"
    """A BOM part has no corresponding line in the supplier quote."""

    SUBSTITUTE_PART = "SUBSTITUTE_PART"
    """Supplier is offering a substitute rather than the exact requested part."""

    PRICE_UNCLEAR = "PRICE_UNCLEAR"
    """The unit price could not be extracted from the quote line."""


class Flag(BaseModel):
    """A detected procurement problem associated with a specific BOM part number."""

    type: FlagType = Field(description="Category of the procurement problem.")
    bom_part_number: str = Field(
        description="The BOM part number this flag is raised against."
    )
    message: str = Field(description="Plain-language description of the problem.")


class Proposal(BaseModel):
    """The complete agent output: all matches, flags, and a plain-language summary."""

    matches: list[Match] = Field(
        description="All QuoteLine-to-BomLine pairings produced by the matching node."
    )
    flags: list[Flag] = Field(
        description="All procurement problems detected by the flag node."
    )
    summary: str = Field(
        description="Plain-language overview of match counts and flag counts by type."
    )


class ExtractionResult(BaseModel):
    """Thin wrapper used with `with_structured_output` to extract quote lines from raw text."""

    lines: list[QuoteLine] = Field(
        description="All line items extracted from the supplier quote."
    )
