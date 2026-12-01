"""Analytics API: datasets for the Python analysis tool, and the endpoint that runs it.

Datasets are built from the knowledge-base documents, limited to the access
levels of the caller's role (same rule as search), so analysis can never reveal
numbers from documents the user could not read.

`incidents`: one row per incident report, from the structured fields in each
incident's metadata header (duration, failed transactions, root-cause category).
"""
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app import config
from app.auth import User
from app.documents import load_documents
from app.rate_limit import rate_limited
from app.rbac import ROLE_ACCESS_LEVELS, Permission, Role
from app.sandbox import run_analysis
from app.tracing import request_metadata

INCIDENT_COLUMNS = {
    "incident_id": "Incident id, e.g. INC-2026-017",
    "title": "Incident title",
    "service": "Affected service, e.g. payment-switch",
    "department": "Owning department",
    "severity": "SEV1 (worst) to SEV3",
    "created_date": "Date of the incident (datetime)",
    "duration_minutes": "Length of the impact in minutes",
    "failed_transactions": "Failed or declined transactions (0 if none)",
    "root_cause_category": "gateway_timeout, certificate_expiry, connection_pool_exhaustion, ...",
    "payment_related": "True if payments were affected",
    "access_level": "public / internal / confidential",
}


@lru_cache(maxsize=1)
def _all_incident_rows() -> tuple[dict[str, Any], ...]:
    rows = []
    for doc in load_documents(config.DOCUMENTS_DIR):
        if doc.document_type != "incident":
            continue
        rows.append({
            "incident_id": doc.doc_id,
            "title": doc.title,
            "service": doc.extra.get("service"),
            "department": doc.department,
            "severity": doc.extra.get("severity"),
            "created_date": doc.created_date.isoformat(),
            "duration_minutes": int(doc.extra.get("duration_minutes", 0)),
            "failed_transactions": int(doc.extra.get("failed_transactions", 0)),
            "root_cause_category": doc.extra.get("root_cause_category"),
            "payment_related": doc.extra.get("payment_related") == "true",
            "access_level": doc.access_level,
        })
    return tuple(rows)


def datasets_for(role: Role) -> dict[str, list[dict[str, Any]]]:
    allowed = set(ROLE_ACCESS_LEVELS[role])
    return {"incidents": [r for r in _all_incident_rows() if r["access_level"] in allowed]}


# --- API -------------------------------------------------------------------

router = APIRouter(prefix="/analytics", tags=["analytics"])


class DatasetInfo(BaseModel):
    name: str
    rows: int
    columns: dict[str, str]
    sample: list[dict[str, Any]]


class RunRequest(BaseModel):
    code: str = Field(min_length=1, max_length=5000, examples=[
        "result = incidents.groupby('root_cause_category')['failed_transactions'].sum()"
        ".sort_values(ascending=False)"
    ])


class RunResponse(BaseModel):
    ok: bool
    result: dict[str, Any] | None = None
    stdout: str = ""
    error: str | None = None


@router.get("/datasets", response_model=list[DatasetInfo])
async def list_datasets(user: User = Depends(rate_limited(Permission.ANALYTICS))) -> list[DatasetInfo]:
    """Datasets available to the analysis code (as pandas DataFrames), for your role."""
    rows = datasets_for(user.role)["incidents"]
    return [DatasetInfo(name="incidents", rows=len(rows), columns=INCIDENT_COLUMNS, sample=rows[:3])]


@router.post("/run", response_model=RunResponse)
async def run(body: RunRequest, user: User = Depends(rate_limited(Permission.ANALYTICS))) -> RunResponse:
    """Run a pandas snippet in the sandbox. Datasets are available as DataFrames
    (`incidents`), plus `pd` and `np`. Assign the answer to `result`.

    Rejected code → 400 with the reason; too slow → 504. An error raised by the
    snippet itself is returned as `ok: false` with the message and line."""
    response = await run_analysis(
        body.code, datasets_for(user.role), langsmith_extra=request_metadata(user)
    )
    return RunResponse(**response)
