"""GraphState TypedDict definition — isolated to break the circular import between
graph.py (which imports nodes) and the nodes (which need GraphState)."""

from __future__ import annotations

from typing import Optional
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from typing import TypedDict
from typing import Any

from rfq_agent.models import BomLine, Flag, Match, Proposal, QuoteLine


class GraphState(TypedDict):
    """Shared mutable state threaded through every node in the rfq-agent graph.

    Fields are populated incrementally: the CLI sets the input fields before
    the graph starts, and each node writes its own output fields before
    returning.
    """

    # --- inputs (set by CLI before graph entry) ---
    bom_lines: list[BomLine]
    quote_text: str
    bom_path: str
    quote_path: str

    # --- node outputs ---
    quote_lines: list[QuoteLine]   # written by extract_quote
    matches: list[Match]           # written by match_to_bom
    flags: list[Flag]              # written by flag_issues
    proposal: Optional[Proposal]   # written by flag_issues
    decision: Optional[str]        # written by human_approval
    decision_reason: Optional[str]  # written by human_approval
    eval_callback: Optional[Any]  # optional LangChain callback for eval token capture
