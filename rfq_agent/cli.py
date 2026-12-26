"""CLI entry point for rfq-agent."""

from __future__ import annotations

import sys

import click
from dotenv import load_dotenv

from rfq_agent.loaders import load_bom, load_quote
from rfq_agent.graph import compiled_graph, GraphState
from rfq_agent.models import Proposal, Flag, Match, FlagType


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _render_proposal(proposal: Proposal) -> None:
    """Print the proposal to stdout in a human-readable format.

    Outputs a header, every match with key pricing/delivery details, every
    flag with its type and message, and the plain-language summary string.

    Args:
        proposal: The assembled :class:`~rfq_agent.models.Proposal` to display.
    """
    click.echo("\n=== RFQ PROPOSAL ===\n")

    # --- Matches -------------------------------------------------------
    click.echo(f"MATCHES ({len(proposal.matches)} total):")
    for i, match in enumerate(proposal.matches, start=1):
        ql = match.quote_line
        bom_pn = match.bom_line.part_number if match.bom_line else "—"
        quote_pn = ql.part_number or "—"

        price_str = (
            f"{ql.unit_price:.4f} {ql.currency}"
            if ql.unit_price is not None
            else "UNKNOWN"
        )
        moq_str = str(ql.moq) if ql.moq is not None else "—"
        lead_str = f"{ql.lead_time_days}d" if ql.lead_time_days is not None else "—"

        click.echo(
            f"  {i}. BOM: {bom_pn}  ←  Quote: {quote_pn}"
            f"  |  confidence: {match.confidence:.2f}"
            f"  |  price: {price_str}"
            f"  |  MOQ: {moq_str}"
            f"  |  lead time: {lead_str}"
        )
        click.echo(f"     reason: {match.reason}")

    # --- Flags ---------------------------------------------------------
    click.echo(f"\nFLAGS ({len(proposal.flags)} total):")
    if proposal.flags:
        for flag in proposal.flags:
            click.echo(f"  [{flag.type.value}] {flag.message}")
    else:
        click.echo("  (none)")

    # --- Summary -------------------------------------------------------
    click.echo(f"\nSUMMARY:\n  {proposal.summary}\n")


# ---------------------------------------------------------------------------
# Click group and commands
# ---------------------------------------------------------------------------


@click.group()
def cli() -> None:
    """rfq-agent: compare a supplier quote against a Bill of Materials."""


@cli.command()
@click.option(
    "--bom",
    required=True,
    type=click.Path(exists=True),
    help="Path to BOM CSV file.",
)
@click.option(
    "--quote",
    required=True,
    type=click.Path(exists=True),
    help="Path to supplier quote .txt file.",
)
def run(bom: str, quote: str) -> None:
    """Load BOM and quote, run the agent pipeline, and collect a human decision.

    Streams the graph until the interrupt before human_approval, renders the
    assembled proposal, then loops until the user enters ``approve`` or
    ``reject`` (optionally followed by a free-text reason).  The decision is
    injected back into graph state before resuming so the approval node can
    write ``outputs/decisions.jsonl``.
    """
    # 1. Load .env so MODEL_NAME / MODEL_PROVIDER / API keys are available.
    load_dotenv()

    # 2. Load BOM and quote; surface schema / file errors as usage errors.
    try:
        bom_lines = load_bom(bom)
    except (OSError, ValueError) as exc:
        raise click.UsageError(str(exc))

    try:
        quote_text = load_quote(quote)
    except OSError as exc:
        raise click.UsageError(str(exc))

    # 3. Build the initial graph state.
    initial_state: GraphState = {
        "bom_lines": bom_lines,
        "quote_text": quote_text,
        "bom_path": bom,
        "quote_path": quote,
        "quote_lines": [],
        "matches": [],
        "flags": [],
        "proposal": None,
        "decision": None,
        "decision_reason": None,
    }

    # 4. Stream graph nodes until the interrupt fires before human_approval.
    thread_config = {"configurable": {"thread_id": "rfq-run"}}
    for _chunk in compiled_graph.stream(initial_state, config=thread_config):
        pass  # run until interrupt

    # 5. Retrieve current state at the interrupt point.
    state = compiled_graph.get_state(config=thread_config)
    proposal: Proposal = state.values["proposal"]

    # 6. Render the proposal to the terminal.
    _render_proposal(proposal)

    # 7. Collect approve/reject in a loop; re-prompt on invalid input.
    decision: str
    reason: str | None
    while True:
        raw = input(
            "Enter decision [approve/reject] (optionally followed by a reason): "
        ).strip()
        parts = raw.split(None, 1)
        decision = parts[0].lower() if parts else ""
        reason = parts[1] if len(parts) > 1 else None
        if decision in ("approve", "reject"):
            break
        click.echo("Invalid input. Please type 'approve' or 'reject'.")

    # 8. Resume graph with the decision injected into state.
    compiled_graph.update_state(
        config=thread_config,
        values={"decision": decision, "decision_reason": reason},
    )
    for _chunk in compiled_graph.stream(None, config=thread_config):
        pass

    click.echo(f"\nDecision '{decision}' recorded.")
