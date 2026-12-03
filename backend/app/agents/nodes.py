"""The agents (graph nodes).

Each node receives the graph state, the run config (so its LLM and tool calls
nest under it in LangSmith) and a stream writer. Through the writer it reports
what it is doing, which the API forwards to the UI's agent activity panel:

    {"type": "agent", "agent": "retrieval", "status": "done", "detail": "..."}
    {"type": "token", "text": "..."}            (response agent, while writing)
    {"type": "sources", "sources": [...]}       (response agent, after writing)

Guardrails (app/guardrails.py): the `guard` node checks the message first;
retrieval drops passages that contain injected instructions; the response is
redacted (card numbers, secrets, prompt fragments) while it streams.

Failures degrade instead of crashing the chat where that is safe:
- supervisor LLM fails      -> route to retrieval (the safe default)
- (research agent failures: see app/agents/research.py)
- query rewriting fails     -> search with the original question
- search fails              -> the answer says search is unavailable, no guessing
- response LLM fails        -> the error propagates; the API sends a safe error event

Design patterns:
- Routing (supervisor): an LLM classifies the question and picks the path.
- RAG with multi-query retrieval: the question is rewritten into up to 3
  search queries, run in parallel (asyncio.gather), then the response agent
  answers from the retrieved passages with citations.
- Graceful degradation: failures fall back to a safe default (see above).
"""
import asyncio
import functools
import logging
import uuid
from datetime import date
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.graph import END
from langgraph.types import StreamWriter
from pydantic import BaseModel, Field

from app import config as app_config
from app import guardrails, llm, search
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


def recent_history(state: ChatState) -> list:
    """Earlier turns to show the LLM: the last CHAT_HISTORY_MESSAGES messages before
    the current question (kept short to save free-tier tokens)."""
    previous = (state.get("messages") or [])[:-1]  # the last one is the current question
    return previous[-app_config.CHAT_HISTORY_MESSAGES:] if app_config.CHAT_HISTORY_MESSAGES else []


def memory_loaded_detail(state: ChatState) -> str:
    """Activity-panel text for what the conversation memory contributes to this turn."""
    earlier = len(state.get("messages") or []) - 1
    if earlier <= 0:
        return "New conversation: no earlier messages"
    used = len(recent_history(state))
    return (f"Loaded {earlier} earlier message{'s' if earlier != 1 else ''} from this conversation"
            f" · the last {used} go to the agents as context")


def memory_saved_detail(stored: int) -> str:
    return (f"Saved this turn (question + answer) · {stored} messages stored for this conversation"
            f" (max {app_config.MEMORY_MAX_STORED_MESSAGES}; oldest are dropped beyond that)")


def search_question(state: ChatState) -> str:
    return state.get("standalone_question") or state["question"]


# --- input guard -----------------------------------------------------------------

@node
async def guard(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    """First node: checks the message before any LLM sees it (app/guardrails.py).
    Blocked messages get a refusal straight away, with no LLM call."""
    emit(writer, "guard", "start", "Checking the message")
    verdict = guardrails.check_input(state["question"])
    if verdict.action != "allow":
        log.warning("guardrail", extra={"action": verdict.action, "rules": verdict.rules,
                                        "role": state["role"], "message_chars": len(state["question"])})

    update: dict = {"question": verdict.text, "blocked": verdict.action == "block"}
    messages = state.get("messages") or []
    if messages and messages[-1].id and verdict.text != messages[-1].content:
        # Store the sanitised text in memory instead (same id replaces the original).
        update["messages"] = [HumanMessage(verdict.text, id=messages[-1].id)]

    if verdict.action == "block":
        emit(writer, "guard", "error", "Blocked: " + "; ".join(verdict.reasons), rules=verdict.rules)
        writer({"type": "token", "text": verdict.refusal})
        update["answer"] = verdict.refusal
        update["messages"] = [*update.get("messages", []), AIMessage(verdict.refusal), *trim_memory(state)]
        # The question (sanitised) and the refusal are remembered, so follow-ups have context.
        stored = min(len(state.get("messages") or []) + 1, app_config.MEMORY_MAX_STORED_MESSAGES)
        emit(writer, "memory", "done", f"Saved the refused turn · {stored} messages stored for this conversation")
        return update
    detail = "Passed" if verdict.action == "allow" else "Flagged: " + "; ".join(verdict.reasons)
    emit(writer, "guard", "done", detail, rules=verdict.rules)
    return update


def route_after_guard(state: ChatState) -> str:
    return END if state.get("blocked") else "supervisor"


# --- supervisor ----------------------------------------------------------------

class Route(BaseModel):
    decision: Literal["retrieve", "research", "direct", "tools", "analyze"] = Field(description="How to handle the message")
    reason: str = Field(description="One short sentence")
    standalone_question: str = Field(
        description="The latest message rewritten to be understandable without the conversation"
    )


@node
async def supervisor(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    emit(writer, "memory", "done", memory_loaded_detail(state))
    emit(writer, "supervisor", "start", "Deciding how to handle the question")
    try:
        route: Route = await llm.ainvoke(
            [SystemMessage(prompts.SUPERVISOR), *recent_history(state), HumanMessage(state["question"])],
            tier="fast",
            build=lambda m: m.with_structured_output(Route),
            run_name="supervisor_decision",
            parent_config=config,
        )
        decision, reason = route.decision, route.reason
        standalone = route.standalone_question.strip() or state["question"]
    except AppError as exc:
        # Can't decide: searching is the safe default (the answer stays grounded).
        log.warning("supervisor_fallback", extra={"error": exc.internal_detail[:200]})
        decision, reason = "retrieve", "Routing unavailable; searching the documents to be safe."
        standalone = state["question"]
    label = {"retrieve": "search the documents", "research": "research across many documents",
             "direct": "answer directly", "tools": "check live enterprise data",
             "analyze": "analyse the incident data with Python"}[decision]
    detail = f"Will {label}: {reason}"
    if standalone != state["question"]:
        detail += f' · Understood as: "{standalone}"'
    emit(writer, "supervisor", "done", detail, route=decision, standalone_question=standalone)
    return {"route": decision, "route_reason": reason, "standalone_question": standalone}


def route_after_supervisor(state: ChatState) -> str:
    return {"retrieve": "retrieval", "research": "research", "tools": "tools",
            "analyze": "analysis"}.get(state.get("route"), "response")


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


def drop_injected(results: list[search.SearchResult]) -> tuple[list[search.SearchResult], list[str]]:
    """Remove passages that contain instructions aimed at the assistant (indirect
    prompt injection). Returns (kept, dropped chunk ids)."""
    kept, dropped = [], []
    for r in results:
        rules = guardrails.scan_document(r.text)
        if rules:
            if r.chunk_id not in dropped:
                dropped.append(r.chunk_id)
                log.warning("guardrail_document", extra={"chunk_id": r.chunk_id, "rules": rules})
        else:
            kept.append(r)
    return kept, dropped


@node
async def retrieval(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    question = search_question(state)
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

    results, dropped = drop_injected([r for resp in responses for r in resp.results])
    sources = select_sources(results)
    docs = sorted({s["doc_id"] for s in sources})
    detail = f"Found {len(sources)} passages from {len(docs)} documents: {', '.join(docs) or 'none'}"
    if dropped:
        detail += f" · 🛡️ dropped {len(dropped)} passage(s) containing instructions: {', '.join(dropped)}"
    emit(writer, "retrieval", "done", detail, sources=len(sources))
    return {"queries": queries, "sources": sources, "retrieval_error": None}


# --- response agent ----------------------------------------------------------------

def format_documents(sources: list[Source]) -> str:
    return "\n\n".join(
        f"[{s['ref']}] ({s['document_type']}, {s['created_date']}, {s['access_level']})\n{s['text']}"
        for s in sources
    )


def build_response_messages(state: ChatState) -> list:
    today = date.today().isoformat()
    route = state.get("route")
    if route in ("tools", "analyze"):
        from app.agents.tool_agents import format_tool_results  # (avoids a circular import)
        if state.get("retrieval_error"):
            documents = f"(document search failed: {state['retrieval_error']})"
        else:
            documents = format_documents(state.get("sources") or []) or "(no documents searched)"
        system = prompts.TOOL_RESPONSE.format(
            today=today, role=state["role"], documents=documents,
            tool_results=format_tool_results(state.get("tool_results") or []))
    elif route not in ("retrieve", "research"):
        system = prompts.NO_SEARCH.format(today=today)
    elif state.get("retrieval_error"):
        system = prompts.SEARCH_UNAVAILABLE
    elif route == "research":
        system = prompts.RESEARCH_RESPONSE.format(
            today=today, role=state["role"],
            notes=state.get("research_notes") or "(no relevant documents found)")
    else:
        documents = format_documents(state.get("sources") or []) or "(no matching documents found)"
        system = prompts.RESPONSE.format(today=today, role=state["role"], documents=documents)
    return [SystemMessage(system), *recent_history(state), HumanMessage(state["question"])]


@node
async def response(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    emit(writer, "response", "start", "Writing the answer")
    parts: list[str] = []
    redactor = guardrails.StreamRedactor()  # output guard, applied while streaming
    async for text in llm.astream_text(
        build_response_messages(state), tier="main", run_name="write_answer", parent_config=config
    ):
        safe = redactor.feed(text)
        if safe:
            parts.append(safe)
            writer({"type": "token", "text": safe})
    tail = redactor.flush()
    if tail:
        parts.append(tail)
        writer({"type": "token", "text": tail})
    answer = "".join(parts).strip()
    sources = state.get("sources") or []
    if sources:
        writer({"type": "sources", "sources": sources})
    if redactor.found:
        kinds = sorted(set(redactor.found))
        log.warning("guardrail_output", extra={"removed": kinds, "role": state["role"]})
        emit(writer, "guard", "done", "Output check: removed " + ", ".join(k.replace("_", " ") for k in kinds))
    emit(writer, "response", "done", f"Answer written ({len(answer.split())} words)")
    # Explicit id: the validator may replace this message with a flagged version.
    return {"answer": answer, "messages": [AIMessage(answer, id=uuid.uuid4().hex), *trim_memory(state)]}


def trim_memory(state: ChatState) -> list[RemoveMessage]:
    """Remove the oldest messages beyond MEMORY_MAX_STORED_MESSAGES (+1 for the
    answer being added), so a long conversation doesn't grow without bound."""
    stored = state.get("messages") or []
    excess = len(stored) + 1 - app_config.MEMORY_MAX_STORED_MESSAGES
    return [RemoveMessage(id=m.id) for m in stored[:max(0, excess)] if m.id]
