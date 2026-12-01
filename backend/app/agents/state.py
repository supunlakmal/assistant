"""Shared graph state.

Security note: `role` is set by the API from the authenticated user and is only
ever read by the agents. No node writes it, and nothing an LLM returns can change
it, so a prompt can't talk the assistant into a higher access level.
"""
from typing import Literal, TypedDict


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


class ChatState(TypedDict, total=False):
    # Input (set by the API)
    question: str
    role: str
    # Supervisor
    route: Literal["retrieve", "direct"]
    route_reason: str
    # Retrieval agent
    queries: list[str]
    sources: list[Source]
    retrieval_error: str | None
    # Response agent
    answer: str
