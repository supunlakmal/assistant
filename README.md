# assistant

Enterprise AI assistant: a FastAPI backend (`backend/`), a Streamlit chat UI (`frontend/`)
and an MCP enterprise-data server (`mcp_server/`).
See each folder's readme for setup. Mock bank documents for the knowledge base are in `data/` (see `data/README.md`).

## Demo users

Authentication uses hard-coded users with stateless JWTs (assignment Option A).
Only salted PBKDF2 password hashes are stored in code (`backend/app/users.py`).

| Role | Email | Password | Permissions |
|---|---|---|---|
| Viewer | `viewer@assistant.example` | `Viewer123!` | chat, search |
| Analyst | `analyst@assistant.example` | `Analyst123!` | chat, search, analytics, mcp |
| Administrator | project owner's account | (not published) | all, including admin tools |

Roles and permissions are defined in `backend/app/rbac.py`. The server reads a
user's role from the user store on every request, never from the token's claims or
the request, so neither a client nor the agent can raise its own access.

**Assumption:** the spec lists *chat* only for Viewer. Chat is granted to every
role because it is the core feature.
