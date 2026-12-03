"""Whole-document access for the research agent, filtered by the user's role.

Search returns chunks, which is right for a focused question. Research questions
("all payment outages last year") need every matching document in full, so the
research agent enumerates documents by metadata here and reads them whole. The
same access rule as search applies: a role only ever sees its allowed levels.

Design patterns:
- Cached singleton: `@lru_cache(maxsize=1)` loads the documents once.
- Same access rule as search: filtering by role happens in the data layer.
"""
from datetime import date
from functools import lru_cache

from app import config
from app.documents import Document, load_documents
from app.rbac import ROLE_ACCESS_LEVELS, Role


@lru_cache(maxsize=1)
def _all_documents() -> tuple[Document, ...]:
    return tuple(load_documents(config.DOCUMENTS_DIR))


def visible(role: Role) -> list[Document]:
    allowed = set(ROLE_ACCESS_LEVELS[role])
    return [d for d in _all_documents() if d.access_level in allowed]


def select(
    role: Role,
    document_types: list[str] | None = None,
    created_after: date | None = None,
    departments: list[str] | None = None,
) -> list[Document]:
    """Documents the role may see that match all given filters, newest first."""
    docs = [
        d for d in visible(role)
        if (not document_types or d.document_type in document_types)
        and (created_after is None or d.created_date >= created_after)
        and (not departments or d.department in departments)
    ]
    return sorted(docs, key=lambda d: d.created_date, reverse=True)


def by_ids(role: Role, doc_ids: list[str]) -> list[Document]:
    """Documents with these ids that the role may see, in the given order."""
    index = {d.doc_id: d for d in visible(role)}
    return [index[i] for i in dict.fromkeys(doc_ids) if i in index]


# Columns of the `documents` table the research planner's Python code runs on.
METADATA_COLUMNS = {
    "doc_id": "e.g. INC-2026-017, RB-004",
    "title": "document title",
    "document_type": "incident, runbook, architecture, policy, product_spec, meeting_notes",
    "department": "payments, digital_banking, infrastructure, core_banking, cards, compliance, security",
    "created_date": "date of the document (datetime)",
    "service": "affected or described service, e.g. payment-switch (None if not set)",
    "severity": "incidents: SEV1 (worst) to SEV3",
    "root_cause_category": "incidents: gateway_timeout, certificate_expiry, connection_pool_exhaustion, ...",
    "payment_related": "incidents: True if payments were affected (False otherwise)",
    "failed_transactions": "incidents: failed transactions (0 if none)",
    "duration_minutes": "incidents: length of the impact in minutes",
}


def metadata_rows(role: Role) -> list[dict]:
    """One row of metadata per document the role may see (no document text), for
    the research agent's Python search plan."""
    rows = []
    for d in visible(role):
        extra = d.extra
        rows.append({
            "doc_id": d.doc_id,
            "title": d.title,
            "document_type": d.document_type,
            "department": d.department,
            "created_date": d.created_date.isoformat(),
            "service": extra.get("service"),
            "severity": extra.get("severity"),
            "root_cause_category": extra.get("root_cause_category"),
            "payment_related": extra.get("payment_related") == "true",
            "failed_transactions": int(extra.get("failed_transactions", 0)),
            "duration_minutes": int(extra.get("duration_minutes", 0)),
        })
    return rows


def render(doc: Document) -> str:
    """A document as the sub-agents read it: metadata header + full body."""
    meta = ", ".join(f"{k}: {v}" for k, v in doc.metadata().items()
                     if k not in ("doc_id", "title", "source_path"))
    return f"=== [{doc.doc_id}] {doc.title}\n({meta})\n{doc.body}"
