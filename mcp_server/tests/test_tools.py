import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools  # noqa: E402
from tools import ToolInputError  # noqa: E402


# --- data consistency -------------------------------------------------------

def test_all_references_point_to_existing_records():
    data = tools.load_data()
    ids = {e["id"] for e in data["employees"]}
    services = {s["name"] for s in data["services"]}
    teams = {e["team"] for e in data["employees"]}
    for e in data["employees"]:
        assert e["manager_id"] in ids | {None}
    for r in data["on_call"]:
        assert {r["primary"], r["secondary"]} <= ids and r["team"] in teams
    for s in data["services"]:
        assert s["tech_lead"] in ids and s["owner_team"] in teams
        assert s["status"] in tools.SERVICE_STATUSES
    for t in data["tickets"]:
        assert t["service"] in services and t["assignee"] in ids
        assert t["status"] in tools.TICKET_STATUSES
        assert all(a["owner"] in ids for a in t["actions"])


# --- tools ------------------------------------------------------------------

def test_find_employee_matches_name_title_and_team():
    assert [e["name"] for e in tools.find_employee("perera")["employees"]] == ["Nimal Perera"]
    assert tools.find_employee("Site Reliability")["count"] == 2
    result = tools.find_employee("kasun")["employees"][0]
    assert result["manager"]["name"] == "Ayesha Fernando"


def test_find_employee_no_match_is_empty_not_error():
    assert tools.find_employee("nobody-like-this")["count"] == 0


def test_on_call_by_service_and_by_team():
    by_service = tools.who_is_on_call("payment-switch")
    assert by_service["team"] == "Payments Platform"
    assert by_service["primary"]["name"] == "Lahiru Gamage"
    assert tools.who_is_on_call("site reliability")["primary"]["name"] == "Chamari de Silva"


def test_get_service_includes_live_status_and_open_tickets():
    s = tools.get_service("Card-Auth-Service ")
    assert s["status"] == "degraded"
    assert {t["id"] for t in s["open_tickets"]} == {"INC-2026-022", "PRB-2026-001"}
    assert "payment-switch" in s["used_by"]


def test_list_services_filters():
    assert [s["name"] for s in tools.list_services(status="degraded")["services"]] == ["card-auth-service"]
    assert all(s["tier"] == 2 for s in tools.list_services(tier=2)["services"])
    assert tools.list_services()["count"] == len(tools.load_data()["services"])


def test_get_tickets_active_by_default_and_counts_open_actions():
    active = tools.get_tickets()
    assert {t["id"] for t in active["tickets"]} == {"INC-2026-022", "PRB-2026-001", "PRB-2026-002"}
    prb = next(t for t in active["tickets"] if t["id"] == "PRB-2026-001")
    assert prb["open_actions"] == 1
    assert tools.get_tickets(status="all", service="payment-switch")["count"] == 2


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: tools.get_service("nope"), "Unknown service"),
        (lambda: tools.find_employee("   "), "must not be empty"),
        (lambda: tools.find_employee("x" * 101), "at most 100"),
        (lambda: tools.list_services(status="broken"), "status must be"),
        (lambda: tools.list_services(tier=7), "tier must be"),
        (lambda: tools.get_tickets(status="weird"), "status must be"),
        (lambda: tools.who_is_on_call("marketing"), "No on-call rota"),
    ],
)
def test_bad_input_raises_safe_error(call, message):
    with pytest.raises(ToolInputError, match=message):
        call()


# --- MCP server -------------------------------------------------------------

def test_server_registers_all_tools_with_schemas():
    import server

    listed = asyncio.run(server.mcp.list_tools())
    assert {t.name for t in listed} == {fn.__name__ for fn in tools.TOOLS}
    get_service = next(t for t in listed if t.name == "get_service")
    assert get_service.inputSchema["required"] == ["name"]
    assert "status" in get_service.description


def test_server_tool_call_round_trip():
    import server

    result = asyncio.run(server.mcp.call_tool("who_is_on_call", {"team_or_service": "mobile-api"}))
    # call_tool returns (content, structured) in recent SDKs, content only in older ones
    content = result[0] if isinstance(result, tuple) else result
    assert json.loads(content[0].text)["team"] == "Digital Banking"


def test_server_rejects_requests_without_the_token():
    from starlette.testclient import TestClient

    import server

    async def ok_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    client = TestClient(server.BearerTokenMiddleware(ok_app, "secret-token"))
    assert client.post("/mcp").status_code == 401
    assert client.post("/mcp", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/mcp", headers={"Authorization": "Bearer secret-token"}).status_code == 200
