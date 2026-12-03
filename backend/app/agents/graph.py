"""The LangGraph graph.

    START -> guard --(blocked)--> END
                   \\--> supervisor --(retrieve)--> retrieval --> response -> validate -> END
                                   |--(research)--> research ---^
                                   |--(tools)-----> tools ------^  (or -> retrieval first)
                                   |--(analyze)---> analysis ---^  (or -> retrieval first)
                                   \\--(direct)--------------------^

The tools agent goes through retrieval when the question also needs documents;
both tool agents do when the role lacks the tool's permission.

The guard (app/guardrails.py) checks every message before any LLM sees it;
a refused message never reaches the supervisor. After the response, the validator
(app/agents/validator.py) checks the answer's citations against what was gathered.

Conversation memory: the graph is compiled with a checkpointer, which saves the
state after every turn under the conversation's `thread_id`. The API opens a
SQLite checkpointer at startup (`use_checkpointer`), so conversations survive a
restart. Tests and scripts that never call it get an in-memory one.

The research agent implements the RLM pattern (app/agents/research.py).
The tools (MCP) and analysis (Python sandbox) agents are in app/agents/tool_agents.py.

Design patterns:
- Workflow graph: the steps and paths are fixed in code; the LLM only chooses
  between known paths, which keeps runs predictable, testable and traceable.
- Routing: conditional edges send each question to one specialist agent.
- Evaluator: every path ends in the validate node.
"""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents import nodes, research, tool_agents, validator
from app.agents.state import ChatState

_graph = None


def build_graph(checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("guard", nodes.guard)
    graph.add_node("supervisor", nodes.supervisor)
    graph.add_node("retrieval", nodes.retrieval)
    graph.add_node("research", research.research)
    graph.add_node("tools", tool_agents.tools)
    graph.add_node("analysis", tool_agents.analysis)
    graph.add_node("response", nodes.response)
    graph.add_node("validate", validator.validate)
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", nodes.route_after_guard, {"supervisor": "supervisor", END: END})
    graph.add_conditional_edges(
        "supervisor", nodes.route_after_supervisor,
        {"retrieval": "retrieval", "research": "research", "tools": "tools",
         "analysis": "analysis", "response": "response"},
    )
    for name in ("tools", "analysis"):
        graph.add_conditional_edges(name, tool_agents.route_after_tools,
                                    {"retrieval": "retrieval", "response": "response"})
    graph.add_edge("retrieval", "response")
    graph.add_edge("research", "response")
    graph.add_edge("response", "validate")
    graph.add_edge("validate", END)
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
