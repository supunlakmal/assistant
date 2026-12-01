"""The LangGraph graph.

    START -> supervisor --(retrieve)--> retrieval -> response -> END
                       \\--(direct)------------------^

Later steps add the research agent (RLM over many documents), conversation
memory and the MCP / analysis tools.
"""
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.agents import nodes
from app.agents.state import ChatState


def build_graph():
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
    return graph.compile()


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()
