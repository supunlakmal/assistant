"""MCP client tests. The MCP session is faked, so no MCP server is needed."""
import asyncio
from types import SimpleNamespace

import pytest
from exceptiongroup import ExceptionGroup
from fastapi.testclient import TestClient

from app import config, mcp_client, rate_limit
from app.errors import MCPUnavailableError, ToolTimeoutError
from app.main import app
from app.mcp_client import MCPToolInputError
from app.rate_limit import RateLimiter


def text_result(text, is_error=False, structured=None):
    return SimpleNamespace(
        content=[SimpleNamespace(text=text)], isError=is_error, structuredContent=structured
    )


# --- result parsing ---------------------------------------------------------

def test_parse_prefers_structured_content_and_unwraps_result():
    assert mcp_client._parse_result(text_result("ignored", structured={"a": 1})) == {"a": 1}
    assert mcp_client._parse_result(text_result("ignored", structured={"result": [1, 2]})) == [1, 2]


def test_parse_falls_back_to_json_text():
    assert mcp_client._parse_result(text_result('{"team": "SRE"}')) == {"team": "SRE"}
    assert mcp_client._parse_result(text_result("plain")) == "plain"


def test_tool_error_message_strips_prefix_and_hides_validation_internals():
    r = text_result("Error executing tool get_service: Unknown service 'x'", is_error=True)
    assert mcp_client._tool_error_message(r, "get_service") == "Unknown service 'x'"
    r = text_result("Error executing tool get_service: 1 validation error for get_serviceArguments ...")
    assert "validation error" not in mcp_client._tool_error_message(r, "get_service")


def test_unwrap_nested_exception_groups():
    inner = ConnectionError("refused")
    assert mcp_client._unwrap(ExceptionGroup("a", [ExceptionGroup("b", [inner])])) is inner


# --- error mapping ----------------------------------------------------------

def run(coro):
    return asyncio.run(coro)


def fake_session(behaviour):
    async def _session_call(method, name, arguments):
        return await behaviour(method, name, arguments)
    return _session_call


def test_connection_failure_becomes_502(monkeypatch):
    async def down(*_):
        raise ExceptionGroup("tg", [ConnectionError("All connection attempts failed")])
    monkeypatch.setattr(mcp_client, "_session_call", fake_session(down))
    with pytest.raises(MCPUnavailableError) as info:
        run(mcp_client.call_tool("get_service", {"name": "x"}))
    assert info.value.status_code == 502
    assert "connection" in info.value.internal_detail


def test_slow_server_becomes_504(monkeypatch):
    async def slow(*_):
        await asyncio.sleep(1)
    monkeypatch.setattr(mcp_client, "_session_call", fake_session(slow))
    monkeypatch.setattr(config, "MCP_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(ToolTimeoutError):
        run(mcp_client.call_tool("get_service", {"name": "x"}))


def test_tool_input_error_passes_through_even_inside_group(monkeypatch):
    async def rejected(*_):
        raise ExceptionGroup("tg", [MCPToolInputError("bad", public_message="Unknown service 'x'")])
    monkeypatch.setattr(mcp_client, "_session_call", fake_session(rejected))
    with pytest.raises(MCPToolInputError) as info:
        run(mcp_client.call_tool("get_service", {"name": "x"}))
    assert info.value.public_message == "Unknown service 'x'"


def test_missing_token_is_unavailable(monkeypatch):
    monkeypatch.setattr(config, "MCP_API_TOKEN", None)
    with pytest.raises(MCPUnavailableError):
        run(mcp_client.call_tool("get_service", {"name": "x"}))


# --- API --------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(rate_limit, "limiter", RateLimiter(capacity=100, refill_per_minute=60))
    return TestClient(app)


def login(client, email, password):
    token = client.post("/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_viewer_is_forbidden_before_any_mcp_call(client, monkeypatch):
    called = []

    async def spy(*args):
        called.append(args)
    monkeypatch.setattr(mcp_client, "_session_call", fake_session(spy))
    headers = login(client, "viewer@assistant.example", "Viewer123!")
    assert client.get("/mcp/tools", headers=headers).status_code == 403
    assert client.post("/mcp/tools/get_service", json={"name": "x"}, headers=headers).status_code == 403
    assert called == []


def test_analyst_can_call_a_tool(client, monkeypatch):
    async def ok(method, name, arguments):
        return {"name": arguments["name"], "status": "operational"}
    monkeypatch.setattr(mcp_client, "_session_call", fake_session(ok))
    headers = login(client, "analyst@assistant.example", "Analyst123!")
    resp = client.post("/mcp/tools/get_service", json={"name": "payment-switch"}, headers=headers)
    assert resp.status_code == 200
    assert resp.json() == {"tool": "get_service",
                           "result": {"name": "payment-switch", "status": "operational"}}


@pytest.mark.parametrize(
    "error, status, message",
    [
        (MCPUnavailableError("down"), 502, "temporarily unavailable"),
        (ToolTimeoutError("slow"), 504, "took too long"),
        (MCPToolInputError("bad", public_message="Unknown service 'x'"), 400, "Unknown service 'x'"),
    ],
)
def test_api_errors_are_safe(client, monkeypatch, error, status, message):
    async def fail(*_):
        raise error
    monkeypatch.setattr(mcp_client, "_session_call", fake_session(fail))
    headers = login(client, "analyst@assistant.example", "Analyst123!")
    resp = client.post("/mcp/tools/get_service", json={"name": "x"}, headers=headers)
    assert resp.status_code == status
    assert message in resp.json()["detail"]
    assert resp.json()["request_id"]
