"""Enterprise-data tools over the mock data in data.json.

Plain functions (no MCP imports), so they can be unit-tested directly; server.py
exposes them as MCP tools. Every function validates its input and raises
ToolInputError with a message that is safe to show to users.
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).resolve().parent / "data.json"

SERVICE_STATUSES = ("operational", "degraded", "maintenance", "outage")
TICKET_STATUSES = ("open", "investigating", "resolved", "closed")
MAX_QUERY_CHARS = 100


class ToolInputError(ValueError):
    """Bad tool input (unknown service, empty query, ...). Message is user-safe."""


@lru_cache(maxsize=1)
def load_data() -> dict[str, Any]:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def _employees() -> dict[str, dict]:
    return {e["id"]: e for e in load_data()["employees"]}


def _person(employee_id: str | None) -> dict | None:
    """Short employee reference used inside other results."""
    e = _employees().get(employee_id or "")
    return {"id": e["id"], "name": e["name"], "title": e["title"], "email": e["email"]} if e else None


def _clean(text: str, field: str) -> str:
    text = (text or "").strip()
    if not text:
        raise ToolInputError(f"{field} must not be empty")
    if len(text) > MAX_QUERY_CHARS:
        raise ToolInputError(f"{field} must be at most {MAX_QUERY_CHARS} characters")
    return text


def _service(name: str) -> dict:
    name = _clean(name, "service").lower()
    for s in load_data()["services"]:
        if s["name"] == name:
            return s
    known = ", ".join(s["name"] for s in load_data()["services"])
    raise ToolInputError(f"Unknown service '{name}'. Known services: {known}")


# --- tools -----------------------------------------------------------------

def find_employee(query: str) -> dict:
    """Employees whose name, title, team, department or email contains `query`."""
    q = _clean(query, "query").lower()
    matches = []
    for e in load_data()["employees"]:
        haystack = " ".join([e["name"], e["title"], e["team"], e["department"], e["email"]]).lower()
        if q in haystack:
            matches.append({**{k: e[k] for k in ("id", "name", "title", "team", "department",
                                                  "email", "location")},
                            "manager": _person(e["manager_id"])})
    return {"query": query, "count": len(matches), "employees": matches}


def who_is_on_call(team_or_service: str) -> dict:
    """Current on-call engineers for a team, or for the team that owns a service."""
    q = _clean(team_or_service, "team_or_service").lower()
    team = next((s["owner_team"] for s in load_data()["services"] if s["name"] == q), None)
    for rota in load_data()["on_call"]:
        if rota["team"].lower() == (team or q).lower() or (team is None and q in rota["team"].lower()):
            return {
                "team": rota["team"],
                "for_service": q if team else None,
                "primary": _person(rota["primary"]),
                "secondary": _person(rota["secondary"]),
                "until": rota["until"],
            }
    teams = ", ".join(r["team"] for r in load_data()["on_call"])
    raise ToolInputError(f"No on-call rota for '{team_or_service}'. Teams with a rota: {teams}")


def get_service(name: str) -> dict:
    """Details for one service: owner, tier, live status, dependencies, runbooks."""
    s = _service(name)
    dependents = [o["name"] for o in load_data()["services"] if s["name"] in o["depends_on"]]
    open_tickets = [
        {"id": t["id"], "title": t["title"], "status": t["status"]}
        for t in load_data()["tickets"]
        if t["service"] == s["name"] and t["status"] in ("open", "investigating")
    ]
    return {
        **{k: s[k] for k in ("name", "description", "owner_team", "tier", "status", "status_note",
                             "depends_on", "runbooks")},
        "tech_lead": _person(s["tech_lead"]),
        "used_by": dependents,
        "open_tickets": open_tickets,
    }


def list_services(status: str | None = None, tier: int | None = None) -> dict:
    """All services, optionally filtered by status and/or tier."""
    if status is not None and status not in SERVICE_STATUSES:
        raise ToolInputError(f"status must be one of {', '.join(SERVICE_STATUSES)}")
    if tier is not None and tier not in (1, 2, 3):
        raise ToolInputError("tier must be 1, 2 or 3")
    services = [
        {k: s[k] for k in ("name", "owner_team", "tier", "status", "status_note")}
        for s in load_data()["services"]
        if (status is None or s["status"] == status) and (tier is None or s["tier"] == tier)
    ]
    return {"count": len(services), "services": services}


def get_tickets(status: str | None = "active", service: str | None = None) -> dict:
    """Incident and problem tickets with their action items.

    status: "active" (open + investigating, the default), "all", or one exact status.
    service: optional service name.
    """
    if status not in ("active", "all", *TICKET_STATUSES):
        raise ToolInputError(f"status must be 'active', 'all' or one of {', '.join(TICKET_STATUSES)}")
    svc = _service(service)["name"] if service else None
    wanted = {"active": {"open", "investigating"}, "all": set(TICKET_STATUSES)}.get(status, {status})
    tickets = []
    for t in load_data()["tickets"]:
        if t["status"] in wanted and (svc is None or t["service"] == svc):
            tickets.append({
                **{k: t[k] for k in ("id", "type", "title", "service", "severity", "status", "opened")},
                "assignee": _person(t["assignee"]),
                "actions": [{**a, "owner": _person(a["owner"])} for a in t["actions"]],
                "open_actions": sum(a["status"] != "done" for a in t["actions"]),
            })
    return {"status": status, "service": svc, "count": len(tickets), "tickets": tickets}


TOOLS = [find_employee, who_is_on_call, get_service, list_services, get_tickets]
