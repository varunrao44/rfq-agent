"""LangGraph node: persist the human approval or rejection decision."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

from rfq_agent.config import DECISIONS_PATH
from rfq_agent.state import GraphState


def human_approval(state: GraphState) -> GraphState:
    """Persist the human decision record to DECISIONS_PATH and return state unchanged.

    By the time this node executes the LangGraph interrupt has already fired and
    the CLI has injected state["decision"] and state["decision_reason"] via
    graph.update_state.  This node's sole responsibility is to write those
    values to the append-only decisions log.
    """
    record: dict = {
        "decision": state["decision"],
        "reason": state["decision_reason"],
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "bom_path": state["bom_path"],
        "quote_path": state["quote_path"],
    }

    Path(DECISIONS_PATH).parent.mkdir(parents=True, exist_ok=True)

    with open(DECISIONS_PATH, "a") as fh:
        fh.write(json.dumps(record) + "\n")

    return state
