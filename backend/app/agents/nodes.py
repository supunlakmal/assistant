"""The agents (graph nodes).

Each node receives the graph state, the run config (so its LLM and tool calls
nest under it in LangSmith) and a stream writer. Through the writer it reports
what it is doing, which the API forwards to the UI's agent activity panel:

    {"type": "agent", "agent": "retrieval", "status": "done", "detail": "..."}
    {"type": "token", "text": "..."}            (response agent, while writing)
    {"type": "sources", "sources": [...]}       (response agent, after writing)

Failures degrade instead of crashing the chat where that is safe:
- supervisor LLM fails      -> route to retrieval (the safe default)
- query rewriting fails     -> search with the original question
- search fails              -> the answer says search is unavailable, no guessing
- response LLM fails        -> the error propagates; the API sends a safe error event
"""
import asyncio
import functools
import logging
from datetime import date
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.types import StreamWriter
from pydantic import BaseModel, Field

from app import llm, search
from app.agents import prompts
from app.agents.state import ChatState, Source
from app.errors import AppError, VectorStoreUnavailableError
from app.rbac import Role

log = logging.getLogger(__name__)

RESULTS_PER_QUERY = 6
MAX_SOURCES = 8
MAX_CHUNKS_PER_DOC = 3


def node(fn):
    """Make the node's run config the current context while it runs.

    On Python 3.11+ asyncio propagates this automatically; on 3.10 (this project)
    it does not, and then LangGraph's stream writer and LangSmith's parent/child
    trace links can't find the running node. Setting it explicitly works on both.
    """
    @functools.wraps(fn)
    async def wrapper(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
        token = var_child_runnable_config.set(config)
        try:
            return await fn(state, config, writer)
        finally:
            var_child_runnable_config.reset(token)
    return wrapper


def emit(writer: StreamWriter, agent: str, status: str, detail: str = "", **data) -> None:
    writer({"type": "agent", "agent": agent, "status": status, "detail": detail, **data})


# --- supervisor ----------------------------------------------------------------

class Route(BaseModel):
    decision: Literal["retrieve", "direct"] = Field(description="How to handle the message")
    reason: str = Field(description="One short sentence")


@node
async def supervisor(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    emit(writer, "supervisor", "start", "Deciding how to handle the question")
    try:
        route: Route = await llm.ainvoke(
            [SystemMessage(prompts.SUPERVISOR), HumanMessage(state["question"])],
            tier="fast",
            build=lambda m: m.with_structured_output(Route),
            run_name="supervisor_decision",
            parent_config=config,
        )
        decision, reason = route.decision, route.reason
    except AppError as exc:
        # Can't decide: searching is the safe default (the answer stays grounded).
        log.warning("supervisor_fallback", extra={"error": exc.internal_detail[:200]})
        decision, reason = "retrieve", "Routing unavailable; searching the documents to be safe."
    label = "search the documents" if decision == "retrieve" else "answer directly"
    emit(writer, "supervisor", "done", f"Will {label}: {reason}", route=decision)
    return {"route": decision, "route_reason": reason}


def route_after_supervisor(state: ChatState) -> str:
    return "retrieval" if state.get("route") == "retrieve" else "response"


# --- retrieval agent -------------------------------------------------------------

class Queries(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3, description="1 to 3 search queries")


def select_sources(results: list[search.SearchResult]) -> list[Source]:
    """Best chunk per id across all queries, highest score first, at most
    MAX_CHUNKS_PER_DOC per document and MAX_SOURCES in total."""
    best: dict[str, search.SearchResult] = {}
    for r in results:
        if r.chunk_id not in best or r.score > best[r.chunk_id].score:
            best[r.chunk_id] = r
    per_doc: dict[str, int] = {}
    sources: list[Source] = []
    for r in sorted(best.values(), key=lambda r: r.score, reverse=True):
        if per_doc.get(r.doc_id, 0) >= MAX_CHUNKS_PER_DOC:
            continue
        per_doc[r.doc_id] = per_doc.get(r.doc_id, 0) + 1
        sources.append(Source(
            ref=f"{r.doc_id} › {r.section}", doc_id=r.doc_id, section=r.section, title=r.title,
            document_type=r.document_type, access_level=r.access_level,
            created_date=r.created_date, source_path=r.source_path, score=r.score,
            text=r.text.split("\n", 1)[-1],  # drop the "doc: title | section" header line
        ))
        if len(sources) == MAX_SOURCES:
            break
    return sources


@node
async def retrieval(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    question = state["question"]
    emit(writer, "retrieval", "start", "Planning search queries")
    try:
        planned: Queries = await llm.ainvoke(
            [SystemMessage(prompts.QUERY_WRITER), HumanMessage(question)],
            tier="fast",
            build=lambda m: m.with_structured_output(Queries),
            run_name="plan_queries",
            parent_config=config,
        )
        queries = [q.strip() for q in planned.queries if len(q.strip()) >= 2][:3] or [question]
    except AppError:
        queries = [question]
    emit(writer, "retrieval", "progress", "Searching: " + " · ".join(queries), queries=queries)

    role = Role(state["role"])  # set by the API from the authenticated user
    try:
        responses = await asyncio.gather(*(
            search.search(role, search.SearchRequest(query=q[:500], top_k=RESULTS_PER_QUERY))
            for q in queries
        ))
    except VectorStoreUnavailableError as exc:
        emit(writer, "retrieval", "error", exc.public_message)
        return {"queries": queries, "sources": [], "retrieval_error": exc.public_message}

    sources = select_sources([r for resp in responses for r in resp.results])
    docs = sorted({s["doc_id"] for s in sources})
    emit(writer, "retrieval", "done",
         f"Found {len(sources)} passages from {len(docs)} documents: {', '.join(docs) or 'none'}",
         sources=len(sources))
    return {"queries": queries, "sources": sources, "retrieval_error": None}


# --- response agent ----------------------------------------------------------------

def format_documents(sources: list[Source]) -> str:
    return "\n\n".join(
        f"[{s['ref']}] ({s['document_type']}, {s['created_date']}, {s['access_level']})\n{s['text']}"
        for s in sources
    )


def build_response_messages(state: ChatState) -> list:
    today = date.today().isoformat()
    if state.get("route") != "retrieve":
        system = prompts.NO_SEARCH.format(today=today)
    elif state.get("retrieval_error"):
        system = prompts.SEARCH_UNAVAILABLE
    else:
        documents = format_documents(state.get("sources") or []) or "(no matching documents found)"
        system = prompts.RESPONSE.format(today=today, role=state["role"], documents=documents)
    return [SystemMessage(system), HumanMessage(state["question"])]


@node
async def response(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    emit(writer, "response", "start", "Writing the answer")
    parts: list[str] = []
    async for text in llm.astream_text(
        build_response_messages(state), tier="main", run_name="write_answer", parent_config=config
    ):
        parts.append(text)
        writer({"type": "token", "text": text})
    answer = "".join(parts).strip()
    sources = state.get("sources") or []
    if sources:
        writer({"type": "sources", "sources": sources})
    emit(writer, "response", "done", f"Answer written ({len(answer.split())} words)")
    return {"answer": answer}
