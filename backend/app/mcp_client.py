"""Client for the MCP enterprise-data server (mcp_server/), plus its API routes.

Each call opens a short streamable-HTTP MCP session, runs one request and closes
it (the server is stateless, so there is nothing to keep open). Failures map to
the shared error types, so users get safe messages and the details go to the log:

- server down / unreachable / bad token / protocol error -> MCPUnavailableError (502)
- slower than MCP_TIMEOUT_SECONDS                         -> ToolTimeoutError (504)
- the tool rejected its input (unknown service, ...)      -> MCPToolInputError (400),
  whose message comes from our own server and is safe to show

RBAC: the routes require the `mcp` permission, checked from the authenticated
user before any call is made. The chat's tools agent (app/agents/tool_agents.py)
checks the same permission before it calls `call_tool`.

Design patterns:
- Adapter: MCP sessions are wrapped behind simple async functions.
- Exception translation: MCP failures become the app's safe error types.
"""
import asyncio
import json
import logging
import time
from datetime import timedelta
from typing import Any

from fastapi import APIRouter, Body, Depends
from langsmith import traceable
from pydantic import BaseModel

from app import config
from app.auth import User
from app.errors import AppError, MCPUnavailableError, ToolTimeoutError
from app.rate_limit import rate_limited
from app.rbac import Permission
from app.tracing import redact, request_metadata

log = logging.getLogger(__name__)

_TOOL_ERROR_PREFIX = "Error executing tool "


class MCPToolInputError(AppError):
    status_code = 400
    public_message = "The enterprise data request was invalid."


class ToolInfo(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


def _parse_result(result) -> Any:
    """Structured content if present, otherwise the text content parsed as JSON."""
    if getattr(result, "structuredContent", None) is not None:
        data = result.structuredContent
        # FastMCP wraps non-dict return values as {"result": ...}
        return data["result"] if set(data) == {"result"} else data
    text = "".join(getattr(c, "text", "") for c in result.content)
    try:
        return json.loads(text)
    except ValueError:
        return text


def _tool_error_message(result, name: str) -> str:
    """User-safe message of a tool error, without FastMCP's 'Error executing tool x:' prefix.
    Argument-validation errors are summarised, since their raw text is library internals."""
    text = "".join(getattr(c, "text", "") for c in result.content).strip()
    if "validation error" in text:
        return f"Invalid or missing arguments for tool '{name}'. See GET /mcp/tools for its input schema."
    if text.startswith(_TOOL_ERROR_PREFIX) and ": " in text:
        text = text.split(": ", 1)[1]
    return text[:300] or "The tool rejected the request."


async def _session_call(method: str, name: str | None, arguments: dict | None) -> Any:
    # Imported here so the API starts even if the mcp package is missing.
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    if not config.MCP_API_TOKEN:
        raise MCPUnavailableError("MCP_API_TOKEN is not set in backend/.env")
    headers = {"Authorization": f"Bearer {config.MCP_API_TOKEN}"}
    timeout = config.MCP_TIMEOUT_SECONDS
    async with streamablehttp_client(config.MCP_SERVER_URL, headers=headers, timeout=timeout) as (
        read, write, _
    ):
        async with ClientSession(read, write) as session:
            await session.initialize()
            if method == "list_tools":
                return (await session.list_tools()).tools
            result = await session.call_tool(
                name, arguments or {}, read_timeout_seconds=timedelta(seconds=timeout)
            )
            if result.isError:
                raw = "".join(getattr(c, "text", "") for c in result.content)
                raise MCPToolInputError(
                    f"tool {name} rejected input: {raw[:500]}",
                    public_message=_tool_error_message(result, name),
                )
            return _parse_result(result)


async def _call(method: str, name: str | None = None, arguments: dict | None = None) -> Any:
    start = time.perf_counter()
    try:
        out = await asyncio.wait_for(
            _session_call(method, name, arguments), config.MCP_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        log.warning("mcp_timeout", extra={"tool": name, "timeout_s": config.MCP_TIMEOUT_SECONDS})
        raise ToolTimeoutError(f"MCP {method} {name or ''} timed out") from None
    except AppError:
        raise
    except BaseException as exc:  # connection errors arrive wrapped in (Base)ExceptionGroups
        if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            raise
        inner = _unwrap(exc)
        if isinstance(inner, AppError):
            raise inner from None
        raise MCPUnavailableError(f"MCP {method} {name or ''} failed: {inner!r}") from exc
    log.info(
        "mcp_call",
        extra={"method": method, "tool": name,
               "duration_ms": round((time.perf_counter() - start) * 1000)},
    )
    return out


def _unwrap(exc: BaseException) -> BaseException:
    """First leaf exception of a (nested) exception group."""
    while hasattr(exc, "exceptions") and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


@traceable(name="mcp.list_tools", run_type="tool")
async def list_tools() -> list[ToolInfo]:
    tools = await _call("list_tools")
    return [
        ToolInfo(name=t.name, description=(t.description or "").strip(), input_schema=t.inputSchema)
        for t in tools
    ]


@traceable(name="mcp.call_tool", run_type="tool", process_inputs=redact, process_outputs=redact)
async def call_tool(name: str, arguments: dict | None = None) -> Any:
    return await _call("call_tool", name, arguments)


# --- API -------------------------------------------------------------------

router = APIRouter(prefix="/mcp", tags=["enterprise data (MCP)"])


@router.get("/tools", response_model=list[ToolInfo])
async def tools_endpoint(user: User = Depends(rate_limited(Permission.MCP))) -> list[ToolInfo]:
    """Tools offered by the MCP enterprise-data server."""
    return await list_tools(langsmith_extra=request_metadata(user))


@router.post("/tools/{name}")
async def call_tool_endpoint(
    name: str,
    arguments: dict[str, Any] = Body(default_factory=dict),
    user: User = Depends(rate_limited(Permission.MCP)),
) -> dict:
    """Call one MCP tool with JSON arguments, e.g. POST /mcp/tools/get_service {"name": "payment-switch"}."""
    extra = {**request_metadata(user, tool=name), "name": f"mcp.{name}"}
    return {"tool": name, "result": await call_tool(name, arguments, langsmith_extra=extra)}
