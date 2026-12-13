"""How the steps are connected."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.config import Settings, get_settings
from app.graph.nodes import ResearchNodes
from app.graph.state import ResearchState
from app.ports import Deps


def build_graph(
    deps: Deps,
    settings: Settings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build the research graph.

    The clarifying question needs a checkpointer: the run stops there and starts
    again later, maybe in another process.
    """

    nodes = ResearchNodes(deps, settings or get_settings())
    graph = StateGraph(ResearchState)
    for name in ("start", "clarify", "ask", "plan", "search", "grade", "write"):
        graph.add_node(name, getattr(nodes, name))

    graph.add_edge(START, "start")
    graph.add_edge("start", "clarify")
    graph.add_conditional_edges("clarify", nodes.after_clarify, ["ask", "plan"])
    graph.add_edge("ask", "clarify")
    graph.add_conditional_edges("plan", nodes.after_plan, ["search", "write"])
    graph.add_edge("search", "grade")
    graph.add_conditional_edges("grade", nodes.after_grade, ["plan", "write"])
    graph.add_edge("write", END)
    return graph.compile(checkpointer=checkpointer)
