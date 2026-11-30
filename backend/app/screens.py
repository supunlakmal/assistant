"""Placeholder endpoints behind each role-gated frontend screen.

Each endpoint returns static dummy data and is protected by the same
permission check + per-user rate limit (`rate_limited`) the real features will
use, so the frontend can
demonstrate that access is enforced server-side, not just hidden in the UI.
The real search / analytics / MCP / admin features will replace these bodies.
"""
from fastapi import APIRouter, Depends

from app.auth import User
from app.rate_limit import rate_limited
from app.rbac import ROLE_PERMISSIONS, Permission
from app.users import USERS

router = APIRouter(prefix="/screens", tags=["screens (placeholder)"])


@router.get("/search")
async def search_screen(user: User = Depends(rate_limited(Permission.SEARCH))) -> dict:
    return {
        "feature": "Knowledge search (hybrid dense + BM25 over Pinecone)",
        "sample_results": [
            {"title": "INC-2025-014: Card payment gateway timeout", "document_type": "incident",
             "department": "payments", "score": 0.91},
            {"title": "Runbook: Restarting the payment switch", "document_type": "runbook",
             "department": "payments", "score": 0.84},
            {"title": "Policy: Customer data retention", "document_type": "policy",
             "department": "compliance", "score": 0.77},
        ],
    }


@router.get("/analytics")
async def analytics_screen(user: User = Depends(rate_limited(Permission.ANALYTICS))) -> dict:
    return {
        "feature": "Python analysis tool over retrieved data",
        "sample_metrics": {
            "incidents_last_12_months": 23,
            "payment_related": 9,
            "mean_time_to_resolve_hours": 3.4,
            "top_root_cause": "Third-party gateway timeouts",
        },
    }


@router.get("/mcp")
async def mcp_screen(user: User = Depends(rate_limited(Permission.MCP))) -> dict:
    return {
        "feature": "MCP server with enterprise data (directory, services, incidents)",
        "sample_employee": {"name": "Nimal Perera", "team": "Payments Platform",
                            "role": "SRE Lead", "on_call": True},
        "sample_service": {"name": "payment-switch", "owner": "Payments Platform",
                           "tier": 1, "status": "operational"},
    }


@router.get("/admin")
async def admin_screen(user: User = Depends(rate_limited(Permission.ADMIN))) -> dict:
    return {
        "feature": "Administrative tools (users, re-indexing, rate limits)",
        "users": [
            {"email": u.email, "name": u.name, "role": u.role.value,
             "permissions": sorted(p.value for p in ROLE_PERMISSIONS[u.role])}
            for u in USERS.values()
        ],
    }
