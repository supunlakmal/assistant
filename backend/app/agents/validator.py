"""Validator agent: checks the finished answer before the turn ends.

    ... -> response -> validate -> END

Guardrails for the two answer-level risks in the spec:
- Hallucinated citations: every citation in the answer must match something the
  agents actually gathered this turn:
      [RB-004 › Steps]          a retrieved passage (its `ref`)
      [INC-2026-017]            a retrieved or researched document (its doc_id)
      [live: get_service]       an MCP tool that was called
      [analysis]                a Python analysis that ran
      [access denied]           a tool refused for the user's role
  A citation that matches nothing gets a visible note appended to the answer, so the
  employee knows it is unverified (the answer has already streamed, so it is flagged
  rather than silently removed).
- Invalid responses: an empty answer is replaced by a safe fallback message; an
  answer with retrieved sources but no citations at all is reported as ungrounded.

The result appears in the activity panel ("Validation results") and the log. As the
last node, it also reports the memory update (the checkpointer saves the turn when
the graph finishes).

Design patterns:
- Evaluator / validation: the answer is checked after it is written. Rule-based
  (no LLM call), so it is fast, free and deterministic.
"""
import logging
import re

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from app.agents.nodes import emit, memory_saved_detail, node
from app.agents.state import ChatState

log = logging.getLogger(__name__)

FALLBACK_ANSWER = (
    "I'm sorry, I couldn't put together an answer to that. Please try rephrasing your "
    "question, or ask about a specific incident, runbook, policy or service."
)

# [ ... ] not followed by "(" (that would be a Markdown link).
_BRACKETS = re.compile(r"\[([^\[\]\n]{1,200})\](?!\()")
# Something that looks like a citation: a document id, a tool or the analysis label.
_DOC_ID = re.compile(r"\b[A-Z]{2,6}-\d{3,4}(?:-\d{3})?\b", re.IGNORECASE)
_TOOL_LABEL = re.compile(r"^(live:\s*[a-z_]+|analysis|access denied)$", re.IGNORECASE)


def normalise(label: str) -> str:
    label = re.sub(r"\s*(›|>|»)\s*", " › ", label.strip())
    label = re.sub(r"^live:\s*", "live: ", label, flags=re.IGNORECASE)
    return label.lower()


def citations(answer: str) -> list[str]:
    """Citation labels in the answer. One bracket may hold several, separated by
    commas or semicolons: [RB-004 › Symptoms, RB-001 › Before you start]."""
    found = []
    for inner in _BRACKETS.findall(answer):
        for part in re.split(r"[;,]\s*", inner):
            part = part.strip()
            if part and (_DOC_ID.search(part) or _TOOL_LABEL.match(part)):
                found.append(part)
    return found


def allowed_labels(state: ChatState) -> set[str]:
    allowed = set()
    for s in state.get("sources") or []:
        allowed.add(normalise(s["ref"]))
        allowed.add(normalise(s["doc_id"]))
    for r in state.get("tool_results") or []:
        if r["kind"] == "mcp":
            allowed.add(normalise(f"live: {r['name']}"))
        elif r["kind"] == "analysis":
            allowed.add("analysis")
        elif r["kind"] == "denied":
            allowed.add("access denied")
    return allowed


def check(state: ChatState) -> dict:
    """Pure check, easy to test. Returns cited, unknown (hallucinated) and problems."""
    answer = (state.get("answer") or "").strip()
    cited = citations(answer)
    allowed = allowed_labels(state)
    unknown = list(dict.fromkeys(c for c in cited if normalise(c) not in allowed))
    problems = []
    if len(answer) < 2:
        problems.append("empty answer")
    if unknown:
        problems.append("citations not found in the gathered sources: " + ", ".join(unknown))
    grounded_route = state.get("route") in ("retrieve", "research") and not state.get("retrieval_error")
    if grounded_route and state.get("sources") and answer and not cited:
        problems.append("answer cites none of the retrieved sources")
    return {"cited": cited, "unknown": unknown, "problems": problems}


@node
async def validate(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    emit(writer, "validator", "start", "Checking the answer and its citations")
    result = check(state)
    answer = (state.get("answer") or "").strip()
    note = ""
    if not answer:
        note = FALLBACK_ANSWER
    elif result["unknown"]:
        labels = ", ".join(f"[{u}]" for u in result["unknown"])
        note = (f"\n\n⚠️ *Note: {labels} could not be matched to the sources retrieved for "
                "this answer, so treat that part as unverified.*")

    if result["problems"]:
        log.warning("answer_validation", extra={"problems": result["problems"], "role": state["role"],
                                                "citations": len(result["cited"])})
        emit(writer, "validator", "error", "Issues: " + "; ".join(result["problems"]),
             unknown_citations=result["unknown"])
    else:
        n = len(result["cited"])
        detail = (f"Citations verified: {n} of {n} match the gathered sources" if n
                  else "No citations needed for this answer")
        emit(writer, "validator", "done", detail)

    # The checkpointer saves the state when this last node finishes.
    emit(writer, "memory", "done", memory_saved_detail(len(state.get("messages") or [])))
    if not note:
        return {}
    writer({"type": "token", "text": note})
    fixed = (answer + note).strip()
    # Replace the stored answer (same message id) so memory keeps the flagged version.
    last = (state.get("messages") or [None])[-1]
    update: dict = {"answer": fixed}
    if isinstance(last, AIMessage) and last.id:
        update["messages"] = [AIMessage(fixed, id=last.id)]
    return update
