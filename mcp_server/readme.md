# MCP enterprise-data server

A separate [MCP](https://modelcontextprotocol.io) server with mock enterprise data
for the fictional Meridian Commercial Bank: employees, on-call rotas, services
(with live status) and incident/problem tickets. The data in `data.json` is
consistent with the knowledge-base documents in `../data/documents`.

## Setup and run (Windows PowerShell)

```powershell
cd mcp_server
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env          # then set MCP_API_TOKEN (same value as in backend/.env)
python server.py                # http://127.0.0.1:8100/mcp
```

## Tools

| Tool | Input | Returns |
|---|---|---|
| `find_employee` | `query` (name, title, team, department or email) | matching employees with manager |
| `who_is_on_call` | `team_or_service` (e.g. `payment-switch`, `Site Reliability`) | primary and secondary on call |
| `get_service` | `name` | owner, tier, live status, dependencies, dependents, runbooks, open tickets |
| `list_services` | optional `status`, `tier` | services with status |
| `get_tickets` | optional `status` (`active` default, `all`, or one status), `service` | tickets with action items |

Bad input (unknown service, empty query, ...) returns an MCP tool error with a
user-safe message.

## Design

- **Transport:** streamable HTTP, stateless (`stateless_http=True`), so it runs as
  its own service and can be scaled or put in Docker.
- **Auth:** every request needs `Authorization: Bearer <MCP_API_TOKEN>`. Only the
  backend has the token; users never reach this server directly. The backend
  checks the user's `mcp` permission (analyst, admin) before calling it.
- **Read-only:** no tool changes data.
- Tool logic lives in `tools.py` as plain functions; `server.py` only registers them.

## Tests

```powershell
python -m pytest
```
