"""The LangGraph graph.

    START -> supervisor --(retrieve)--> retrieval -> response -> END
                       \\--(direct)------------------^

Conversation memory: the graph is compiled with a checkpointer, which saves the
state after every turn under the conversation's `thread_id`. The API opens a
SQLite checkpointer at startup (`use_checkpointer`), so conversations survive a
restart. Tests and scripts that never call it get an in-memory one.

Later steps add the research agent (RLM over many documents) and the MCP /
analysis tools.
"""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents import nodes
from app.agents.state import ChatState

_graph = None


def build_graph(checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("supervisor", nodes.supervisor)
    graph.add_node("retrieval", nodes.retrieval)
    graph.add_node("response", nodes.response)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor", nodes.route_after_supervisor, {"retrieval": "retrieval", "response": "response"}
    )
    graph.add_edge("retrieval", "response")
    graph.add_edge("response", END)
    return graph.compile(checkpointer=checkpointer)


def use_checkpointer(checkpointer) -> None:
    """Rebuild the shared graph with `checkpointer` (called at API startup)."""
    global _graph
    _graph = build_graph(checkpointer)


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph(InMemorySaver())
    return _graph
