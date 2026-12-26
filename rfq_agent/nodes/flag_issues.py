"""LangGraph node: deterministically detect procurement flag issues."""

from __future__ import annotations

import datetime
from collections import Counter

from rfq_agent.state import GraphState
from rfq_agent.models import BomLine, Flag, FlagType, Match, Proposal, QuoteLine


def flag_issues(state: GraphState) -> GraphState:
    """Check every Match and BomLine for procurement problems and assemble a Proposal.

    No LLM calls are made; all logic is pure Python.
    """
    matches: list[Match] = state["matches"]
    bom_lines: list[BomLine] = state["bom_lines"]

    flags: list[Flag] = []

    # Track which BomLines are referenced by at least one match.
    matched_bom_parts: set[str] = set()

    for match in matches:
        ql: QuoteLine = match.quote_line
        bom: BomLine | None = match.bom_line

        # --- Rule 1a: quote line has no corresponding BOM line ---
        if bom is None:
            flags.append(
                Flag(
                    type=FlagType.MISSING_LINE,
                    bom_part_number=ql.part_number or "UNKNOWN",
                    message="No BOM line matched this quote line.",
                )
            )
            continue  # remaining rules require a valid bom_line

        matched_bom_parts.add(bom.part_number)

        # --- Rule 2: MOQ exceeds the buyer's required quantity ---
        if ql.moq is not None and ql.moq > bom.quantity_needed:
            flags.append(
                Flag(
                    type=FlagType.MOQ_ABOVE_NEED,
                    bom_part_number=bom.part_number,
                    message=(
                        f"Supplier MOQ {ql.moq} exceeds required quantity "
                        f"{bom.quantity_needed}."
                    ),
                )
            )

        # --- Rule 3: lead time would push delivery past the need-by date ---
        if ql.lead_time_days is not None:
            delivery_date = datetime.date.today() + datetime.timedelta(
                days=ql.lead_time_days
            )
            if delivery_date > bom.need_by_date:
                flags.append(
                    Flag(
                        type=FlagType.LEAD_TIME_TOO_LONG,
                        bom_part_number=bom.part_number,
                        message=(
                            f"Estimated delivery {delivery_date} is after the "
                            f"need-by date {bom.need_by_date}."
                        ),
                    )
                )

        # --- Rule 4: supplier is offering a substitute part ---
        if ql.is_substitute:
            flags.append(
                Flag(
                    type=FlagType.SUBSTITUTE_PART,
                    bom_part_number=bom.part_number,
                    message="Supplier is offering a substitute part.",
                )
            )

        # --- Rule 5: unit price could not be extracted ---
        if ql.unit_price is None:
            flags.append(
                Flag(
                    type=FlagType.PRICE_UNCLEAR,
                    bom_part_number=bom.part_number,
                    message="Unit price could not be extracted from the quote line.",
                )
            )

    # --- Rule 1b: BOM lines that have no matching quote line at all ---
    for bom in bom_lines:
        if bom.part_number not in matched_bom_parts:
            flags.append(
                Flag(
                    type=FlagType.MISSING_LINE,
                    bom_part_number=bom.part_number,
                    message="BOM part has no corresponding line in the quote.",
                )
            )

    # --- Build summary string ---
    type_counts: Counter[str] = Counter(f.type.value for f in flags)
    match_count = len(matches)

    if type_counts:
        flag_parts = ", ".join(
            f"{count} {flag_type}" for flag_type, count in sorted(type_counts.items())
        )
        summary = f"{match_count} matches found. Flags: {flag_parts}."
    else:
        summary = f"{match_count} matches found. No flags."

    proposal = Proposal(matches=matches, flags=flags, summary=summary)

    return {**state, "flags": flags, "proposal": proposal}
