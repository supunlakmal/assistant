"""Shared graph state.

Security note: `role` is set by the API from the authenticated user and is only
ever read by the agents. No node writes it, and nothing an LLM returns can change
it, so a prompt can't talk the assistant into a higher access level.

Memory: `messages` is the conversation (questions and answers only, no retrieved
documents). It is saved per conversation by the LangGraph checkpointer and grows
through the `add_messages` reducer; every other field is reset at the start of
each turn by the API, so nothing from the previous turn's retrieval leaks into
the next one.

Design patterns:
- Shared state: every node reads from and writes to one typed state object
  (similar to a Redux store); `add_messages` is the reducer for memory.
- Short-term memory: the checkpointer saves `messages` per conversation.
"""
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Source(TypedDict):
    ref: str  # citation label, e.g. "RB-004 › Steps"
    doc_id: str
    section: str
    title: str
    document_type: str
    access_level: str
    created_date: str
    source_path: str
    score: float
    text: str


class ToolResult(TypedDict):
    kind: str  # "mcp" | "analysis" | "denied"
    name: str  # tool name, "python_analysis", or the permission that was missing
    arguments: dict
    ok: bool
    output: str  # JSON / table text given to the response agent (or the safe error message)


class ChatState(TypedDict, total=False):
    # Input (set by the API)
    question: str
    role: str
    # Conversation memory (persisted by the checkpointer)
    messages: Annotated[list[AnyMessage], add_messages]
    # Input guard: True when the message was refused (the graph ends there)
    blocked: bool
    # Supervisor
    route: Literal["retrieve", "research", "direct", "tools", "analyze"]
    route_reason: str
    standalone_question: str  # the question rewritten to make sense without the history
    # Retrieval agent
    queries: list[str]
    sources: list[Source]
    retrieval_error: str | None
    # Research agent (RLM): aggregated notes from the sub-agents
    research_notes: str
    # Tools agent (MCP) and analysis agent (Python sandbox)
    tool_results: list[ToolResult]
    also_search: bool  # the tools agent wants document search as well
    # Response agent
    answer: str
