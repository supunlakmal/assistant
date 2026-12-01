"""MCP server exposing Meridian Bank enterprise data (mock) over streamable HTTP.

Run (from mcp_server/):
    python server.py                       # http://127.0.0.1:8100/mcp

Security: every request must carry `Authorization: Bearer <MCP_API_TOKEN>`. The
backend holds the same token and is the only intended client; users never talk
to this server directly. The backend also checks the user's `mcp` permission
before any call, so RBAC is enforced before a request ever gets here.
"""
import hmac
import json
import logging
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

import tools

load_dotenv(Path(__file__).resolve().parent / ".env")

HOST = os.getenv("MCP_HOST", "127.0.0.1")
PORT = int(os.getenv("MCP_PORT", "8100"))
API_TOKEN = os.getenv("MCP_API_TOKEN", "")
# Host headers accepted (DNS-rebinding protection). Docker Compose adds "mcp:*",
# the name the backend uses to reach this container.
ALLOWED_HOSTS = [h.strip() for h in os.getenv(
    "MCP_ALLOWED_HOSTS", "127.0.0.1:*,localhost:*,[::1]:*").split(",") if h.strip()]

log = logging.getLogger("mcp_server")

mcp = FastMCP(
    "meridian-enterprise-data",
    instructions=(
        "Read-only enterprise data for Meridian Commercial Bank: employees, on-call "
        "rotas, services and their live status, incident and problem tickets."
    ),
    stateless_http=True,  # no per-client session state; any replica can serve a call
    json_response=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=ALLOWED_HOSTS),
)


# Each tool's name, description and input schema come from the function's name,
# docstring and type hints. A ToolInputError raised inside becomes an MCP tool
# error result (isError=True) carrying its user-safe message.
for _fn in tools.TOOLS:
    mcp.tool()(_fn)


class BearerTokenMiddleware:
    """Pure ASGI check of the shared token (constant-time compare)."""

    def __init__(self, app, token: str) -> None:
        self.app, self.token = app, token.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            auth = dict(scope["headers"]).get(b"authorization", b"")
            if not (self.token and hmac.compare_digest(auth, b"Bearer " + self.token)):
                body = json.dumps({"detail": "Unauthorized"}).encode()
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def create_app():
    if not API_TOKEN:
        raise RuntimeError("MCP_API_TOKEN is not set. Copy mcp_server/.env.example to .env.")
    return BearerTokenMiddleware(mcp.streamable_http_app(), API_TOKEN)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(create_app(), host=HOST, port=PORT)
