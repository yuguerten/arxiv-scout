"""How the steps are connected.

start -> clarify <-> ask -> scout -> brief <-> confirm
      -> supervise <-> research -> write
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.config import Settings, get_settings
from app.graph.nodes import ResearchNodes
from app.graph.state import ResearchState
from app.ports import Deps

NODES = (
    "start",
    "clarify",
    "ask",
    "scout",
    "brief",
    "confirm",
    "supervise",
    "research",
    "write",
)


def build_graph(
    deps: Deps,
    settings: Settings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build the research graph.

    The pauses (a clarifying question, the brief to confirm) need a
    checkpointer: the run stops there and starts again later.
    """

    nodes = ResearchNodes(deps, settings or get_settings())
    graph = StateGraph(ResearchState)
    for name in NODES:
        graph.add_node(name, getattr(nodes, name))

    graph.add_edge(START, "start")
    graph.add_edge("start", "clarify")
    graph.add_conditional_edges("clarify", nodes.after_clarify, ["ask", "scout"])
    graph.add_edge("ask", "clarify")
    graph.add_edge("scout", "brief")
    graph.add_conditional_edges("brief", nodes.after_brief, ["confirm", "supervise"])
    graph.add_conditional_edges("confirm", nodes.after_confirm, ["brief", "supervise"])
    graph.add_conditional_edges(
        "supervise", nodes.after_supervise, ["research", "write"]
    )
    graph.add_edge("research", "supervise")
    graph.add_edge("write", END)
    return graph.compile(checkpointer=checkpointer)
