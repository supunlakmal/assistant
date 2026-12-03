"""Role-based access control: roles, permissions and the mapping between them.

This module is pure data + lookups (no FastAPI), so the API layer and the
agent/tool layer can share one source of truth. Every tool call must be
checked with `has_permission` using the role of the *authenticated user*,
never a role the LLM or the request body claims.

Design patterns:
- Policy as data: roles and permissions are plain lookup tables, one source of
  truth shared by the API layer and the agent / tool layer.
"""
from enum import Enum


class Role(str, Enum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMIN = "admin"


class Permission(str, Enum):
    CHAT = "chat"            # talk to the assistant
    SEARCH = "search"        # knowledge-base search tool
    ANALYTICS = "analytics"  # Python analysis tool
    MCP = "mcp"              # MCP enterprise-data tools
    ADMIN = "admin"          # administrative tools


# From the assignment spec. Assumption: CHAT is granted to every role, since
# the spec lists it only for Viewer but chat is the core feature.
ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.VIEWER: frozenset({Permission.CHAT, Permission.SEARCH}),
    Role.ANALYST: frozenset(
        {Permission.CHAT, Permission.SEARCH, Permission.ANALYTICS, Permission.MCP}
    ),
    Role.ADMIN: frozenset(Permission),  # all permissions
}


def has_permission(role: Role, permission: Permission) -> bool:
    return permission in ROLE_PERMISSIONS[role]


# Which document access levels each role may retrieve (knowledge search, and
# later the agents' retrieval tool). Enforced as a vector-store filter on the
# server, so it applies however the search is triggered.
ROLE_ACCESS_LEVELS: dict[Role, tuple[str, ...]] = {
    Role.VIEWER: ("public", "internal"),
    Role.ANALYST: ("public", "internal", "confidential"),
    Role.ADMIN: ("public", "internal", "confidential"),
}
