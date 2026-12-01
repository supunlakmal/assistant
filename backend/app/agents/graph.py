"""The LangGraph graph.

    START -> guard --(blocked)--> END
                   \\--> supervisor --(retrieve)--> retrieval --> response -> END
                                   |--(research)--> research ---^
                                   \\--(direct)--------------------^

The guard (app/guardrails.py) checks every message before any LLM sees it;
a refused message never reaches the supervisor.

Conversation memory: the graph is compiled with a checkpointer, which saves the
state after every turn under the conversation's `thread_id`. The API opens a
SQLite checkpointer at startup (`use_checkpointer`), so conversations survive a
restart. Tests and scripts that never call it get an in-memory one.

The research agent implements the RLM pattern (app/agents/research.py).
Later steps add the MCP / analysis tools.
"""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents import nodes, research
from app.agents.state import ChatState

_graph = None


def build_graph(checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("guard", nodes.guard)
    graph.add_node("supervisor", nodes.supervisor)
    graph.add_node("retrieval", nodes.retrieval)
    graph.add_node("research", research.research)
    graph.add_node("response", nodes.response)
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", nodes.route_after_guard, {"supervisor": "supervisor", END: END})
    graph.add_conditional_edges(
        "supervisor", nodes.route_after_supervisor,
        {"retrieval": "retrieval", "research": "research", "response": "response"},
    )
    graph.add_edge("retrieval", "response")
    graph.add_edge("research", "response")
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
