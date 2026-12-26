"""LangGraph state definition and graph construction for rfq-agent."""

from __future__ import annotations

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# GraphState lives in rfq_agent.state to avoid a circular import
# (nodes need GraphState; graph.py imports nodes).
from rfq_agent.state import GraphState  # noqa: F401 — re-exported for callers
from rfq_agent.nodes.extract_quote import extract_quote
from rfq_agent.nodes.match_to_bom import match_to_bom
from rfq_agent.nodes.flag_issues import flag_issues
from rfq_agent.nodes.human_approval import human_approval


def build_graph():
    """Build and return the compiled rfq-agent LangGraph workflow.

    Graph is linear: extract_quote → match_to_bom → flag_issues → human_approval.
    The graph interrupts before human_approval to allow CLI-side proposal rendering
    and user input collection.

    A MemorySaver checkpointer is required for get_state() and update_state()
    to work across the interrupt boundary.
    """
    graph = StateGraph(GraphState)

    graph.add_node("extract_quote", extract_quote)
    graph.add_node("match_to_bom", match_to_bom)
    graph.add_node("flag_issues", flag_issues)
    graph.add_node("human_approval", human_approval)

    graph.set_entry_point("extract_quote")
    graph.add_edge("extract_quote", "match_to_bom")
    graph.add_edge("match_to_bom", "flag_issues")
    graph.add_edge("flag_issues", "human_approval")
    graph.add_edge("human_approval", END)

    checkpointer = MemorySaver()
    return graph.compile(interrupt_before=["human_approval"], checkpointer=checkpointer)


# Module-level compiled graph singleton.
compiled_graph = build_graph()
