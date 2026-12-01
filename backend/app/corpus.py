"""Whole-document access for the research agent, filtered by the user's role.

Search returns chunks, which is right for a focused question. Research questions
("all payment outages last year") need every matching document in full, so the
research agent enumerates documents by metadata here and reads them whole. The
same access rule as search applies: a role only ever sees its allowed levels.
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


def render(doc: Document) -> str:
    """A document as the sub-agents read it: metadata header + full body."""
    meta = ", ".join(f"{k}: {v}" for k, v in doc.metadata().items()
                     if k not in ("doc_id", "title", "source_path"))
    return f"=== [{doc.doc_id}] {doc.title}\n({meta})\n{doc.body}"
