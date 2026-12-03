"""Tools agent (MCP enterprise data) and analysis agent (Python sandbox).

Both are graph nodes behind the supervisor:

    supervisor --(tools)--> tools ----(also_search)--> retrieval --> response
                         |            \\---------------------------^
                         \\-(analyze)-> analysis ------------------^

RBAC at the tool level: each agent checks the authenticated user's permission
(`mcp` / `analytics`, from app/rbac.py) before calling anything. The role comes
from the graph state, set by the API from the login, never from the LLM. A role
without the permission gets a polite note and a document search instead, so the
question is still answered as well as that role allows.

Tool output is treated like a retrieved document: it is scanned for injected
instructions and passed to the response agent as data. Failures (MCP down, tool
timeout, invalid arguments, quota) become a sentence in the answer, not a crash.

Design patterns:
- Tool use: the LLM chooses a tool and its arguments; code checks and runs it.
- Code as a tool: the analysis agent writes pandas code, the sandbox runs it,
  because LLMs are unreliable at arithmetic.
- Parallelization: independent tool calls run at the same time (asyncio.gather).
- Permission check before action: RBAC is enforced in code, not by the prompt.
"""
import asyncio
import json
import logging
from datetime import date
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter
from pydantic import BaseModel, Field

from app import analytics, guardrails, llm, mcp_client, sandbox
from app.agents import prompts
from app.agents.nodes import emit, node, search_question
from app.agents.state import ChatState, ToolResult
from app.errors import AppError
from app.rbac import Permission, Role, has_permission

log = logging.getLogger(__name__)

MAX_TOOL_OUTPUT = 4000     # characters of each tool's JSON given to the LLM
MAX_TABLE_ROWS = 40        # rows of an analysis table given to the LLM
ANALYSIS_ATTEMPTS = 2      # first try + one self-correction

ToolName = Literal["find_employee", "who_is_on_call", "get_service", "list_services", "get_tickets"]
# Which planner field feeds which argument of each MCP tool.
TOOL_ARGUMENTS: dict[str, dict[str, str]] = {
    "find_employee": {"query": "query"},
    "who_is_on_call": {"team_or_service": "team_or_service"},
    "get_service": {"name": "service"},
    "list_services": {"status": "status", "tier": "tier"},
    "get_tickets": {"status": "status", "service": "service"},
}


def denied(permission: Permission, role: str, what: str) -> ToolResult:
    return ToolResult(
        kind="denied", name=permission.value, arguments={}, ok=False,
        output=f"The employee's role ({role}) is not allowed to use {what}. "
               "Only analysts and admins can. Answer from the documents if possible.")


def safe_output(text: str, label: str) -> tuple[str, bool]:
    """Truncate tool output and drop it if it carries injected instructions."""
    if guardrails.scan_document(text):
        log.warning("guardrail_tool_output", extra={"tool": label})
        return "(output withheld: it contained instructions aimed at the assistant)", False
    if len(text) > MAX_TOOL_OUTPUT:
        text = text[:MAX_TOOL_OUTPUT] + " …(truncated)"
    return text, True


# --- tools agent (MCP) --------------------------------------------------------------------

class ToolCall(BaseModel):
    tool: ToolName
    query: str | None = Field(default=None, description="find_employee: name, title, team or department")
    team_or_service: str | None = Field(default=None, description="who_is_on_call: team or service name")
    service: str | None = Field(default=None, description="get_service (required) / get_tickets: service name")
    status: str | None = Field(default=None, description="list_services or get_tickets status filter")
    tier: int | None = Field(default=None, description="list_services: 1, 2 or 3")

    def arguments(self) -> dict:
        fields = TOOL_ARGUMENTS[self.tool]
        return {arg: getattr(self, f) for arg, f in fields.items() if getattr(self, f) not in (None, "")}


class ToolPlan(BaseModel):
    calls: list[ToolCall] = Field(min_length=1, max_length=3)
    also_search: bool = Field(default=False, description="Also search the internal documents")


async def run_tool(call: ToolCall) -> ToolResult:
    args = call.arguments()
    try:
        data = await mcp_client.call_tool(call.tool, args)
    except AppError as exc:  # unavailable, timeout or rejected input: all have safe messages
        log.warning("chat_tool_failed", extra={"tool": call.tool, "error": exc.internal_detail[:200]})
        return ToolResult(kind="mcp", name=call.tool, arguments=args, ok=False, output=exc.public_message)
    output, ok = safe_output(json.dumps(data, ensure_ascii=False, default=str), call.tool)
    return ToolResult(kind="mcp", name=call.tool, arguments=args, ok=ok, output=output)


def describe_call(r: ToolResult) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in r.get("arguments", {}).items())
    return f"{r['name']}({args})"


@node
async def tools(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    role = state["role"]
    emit(writer, "tools", "start", "Checking live enterprise data")
    if not has_permission(Role(role), Permission.MCP):
        emit(writer, "tools", "error",
             f"Your role ({role}) can't use live enterprise data; searching the documents instead")
        return {"tool_results": [denied(Permission.MCP, role, "live enterprise data (MCP tools)")],
                "also_search": True}

    question = search_question(state)
    try:
        plan: ToolPlan = await llm.ainvoke(
            [SystemMessage(prompts.TOOLS_PLANNER), HumanMessage(question)],
            tier="fast", build=lambda m: m.with_structured_output(ToolPlan),
            run_name="plan_tool_calls", parent_config=config,
        )
    except AppError as exc:
        log.warning("tools_plan_failed", extra={"error": exc.internal_detail[:200]})
        emit(writer, "tools", "error", "Couldn't plan the tool calls; searching the documents instead")
        return {"tool_results": [], "also_search": True}

    calls = plan.calls[:3]
    emit(writer, "tools", "progress", "Calling: " + " · ".join(
        describe_call({"name": c.tool, "arguments": c.arguments()}) for c in calls))
    results = list(await asyncio.gather(*(run_tool(c) for c in calls)))
    ok = [r for r in results if r["ok"]]
    detail = f"{len(ok)} of {len(results)} calls succeeded"
    failed = [f"{r['name']}: {r['output']}" for r in results if not r["ok"]]
    if failed:
        detail += " · " + "; ".join(failed)
    if plan.also_search:
        detail += " · will also search the documents"
    emit(writer, "tools", "done" if ok else "error", detail, tools=[r["name"] for r in results])
    return {"tool_results": results, "also_search": plan.also_search or not ok}


def route_after_tools(state: ChatState) -> str:
    return "retrieval" if state.get("also_search") else "response"


# --- analysis agent (Python sandbox) ---------------------------------------------------------

class AnalysisCode(BaseModel):
    code: str = Field(description="pandas code that assigns the answer to `result`")


def format_result(response: dict) -> str:
    """The sandbox result as text for the response agent."""
    result = response.get("result")
    parts = []
    if response.get("stdout"):
        parts.append("printed output:\n" + response["stdout"][:1000])
    if result is None:
        parts.append("(the code did not set `result`)")
    elif result["type"] == "value":
        parts.append(f"result: {result['value']}")
    else:
        rows = result["rows"][:MAX_TABLE_ROWS]
        lines = [" | ".join(result["columns"])] + [" | ".join(str(v) for v in row) for row in rows]
        if result["total_rows"] > len(rows):
            lines.append(f"... ({result['total_rows']} rows in total)")
        parts.append("\n".join(lines))
    return "\n".join(parts)


@node
async def analysis(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    role = state["role"]
    emit(writer, "analysis", "start", "Preparing a Python analysis of the incident data")
    if not has_permission(Role(role), Permission.ANALYTICS):
        emit(writer, "analysis", "error",
             f"Your role ({role}) can't run analyses; searching the documents instead")
        return {"tool_results": [denied(Permission.ANALYTICS, role, "the Python analysis tool")],
                "also_search": True}

    datasets = analytics.datasets_for(Role(role))  # only incidents this role may read
    rows = datasets["incidents"]
    system = prompts.ANALYSIS_CODER.format(
        today=date.today().isoformat(), rows=len(rows),
        columns="\n".join(f"- {k}: {v}" for k, v in analytics.INCIDENT_COLUMNS.items()),
        sample=json.dumps(rows[0], default=str) if rows else "(none)")
    messages = [SystemMessage(system), HumanMessage(search_question(state))]

    code, error = "", "not run"
    for attempt in range(1, ANALYSIS_ATTEMPTS + 1):
        try:
            written: AnalysisCode = await llm.ainvoke(
                messages, tier="fast", build=lambda m: m.with_structured_output(AnalysisCode),
                run_name=f"write_analysis_code_{attempt}", parent_config=config,
            )
        except AppError as exc:
            error = exc.public_message
            break
        code = written.code.strip()
        emit(writer, "analysis", "progress", f"Running code (attempt {attempt}) in the sandbox", code=code)
        try:
            response = await sandbox.run_analysis(code, datasets)
        except sandbox.SandboxViolation as exc:  # rejected before running: let the LLM fix it
            response = {"ok": False, "error": exc.public_message}
        except AppError as exc:  # timeout or sandbox failure: don't retry
            error = exc.public_message
            break
        if response["ok"]:
            output, ok = safe_output(format_result(response), "python_analysis")
            writer({"type": "analysis", "code": code, "result": response.get("result")})
            emit(writer, "analysis", "done",
                 f"Computed over {len(rows)} incidents your role can see"
                 + (f" (fixed on attempt {attempt})" if attempt > 1 else ""))
            return {"tool_results": [ToolResult(kind="analysis", name="python_analysis",
                                                 arguments={"code": code}, ok=ok, output=output)],
                    "also_search": False}
        error = response.get("error") or "unknown error"
        messages = [*messages, HumanMessage(prompts.ANALYSIS_RETRY.format(code=code, error=error))]
        emit(writer, "analysis", "progress", f"Attempt {attempt} failed: {error[:200]}")

    emit(writer, "analysis", "error", f"Analysis failed: {error[:200]}")
    return {"tool_results": [ToolResult(kind="analysis", name="python_analysis",
                                        arguments={"code": code}, ok=False,
                                        output=f"The analysis could not be completed: {error[:300]}")],
            "also_search": False}


def format_tool_results(results: list[ToolResult]) -> str:
    if not results:
        return "(no tool results)"
    blocks = []
    for r in results:
        label = "analysis" if r["kind"] == "analysis" else f"live: {r['name']}"
        if r["kind"] == "denied":
            label = "access denied"
        status = "ok" if r["ok"] else "FAILED"
        call = "" if r["kind"] != "mcp" else f" {describe_call(r)}"
        blocks.append(f"[{label}]{call} ({status})\n{r['output']}")
    return "\n\n".join(blocks)
