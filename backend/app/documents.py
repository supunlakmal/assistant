"""Load the knowledge-base documents (Markdown with a metadata header).

Each file in DOCUMENTS_DIR looks like:

    ---
    doc_id: INC-2026-002
    title: Payment-switch database connection pool exhaustion
    document_type: incident
    department: payments
    access_level: internal
    created_date: 2026-01-14
    service: payment-switch        # optional extra fields are kept in `extra`
    ---
    # Markdown body...

The header is deliberately simple `key: value` lines (no nested YAML), so it is
parsed here without a YAML dependency. Every document is validated on load so a
bad file fails loudly at ingestion time instead of producing bad search results.
"""
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

DOCUMENT_TYPES = frozenset(
    {"incident", "runbook", "architecture", "policy", "product_spec", "meeting_notes"}
)
ACCESS_LEVELS = ("public", "internal", "confidential")  # least to most restricted
REQUIRED_FIELDS = ("doc_id", "title", "document_type", "department", "access_level", "created_date")


class DocumentError(ValueError):
    """A document file is malformed. The message names the file and the problem."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    document_type: str
    department: str
    access_level: str
    created_date: date
    body: str
    source_path: str  # relative to the documents directory, for attribution
    extra: dict[str, str] = field(default_factory=dict)  # e.g. service, severity

    def metadata(self) -> dict[str, str]:
        """Flat metadata for the vector store (strings only, date as ISO)."""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "document_type": self.document_type,
            "department": self.department,
            "access_level": self.access_level,
            "created_date": self.created_date.isoformat(),
            "source_path": self.source_path,
            **self.extra,
        }


def _split_front_matter(text: str, name: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise DocumentError(f"{name}: must start with a '---' metadata header")
    try:
        end = next(i for i, line in enumerate(lines[1:], start=1) if line.strip() == "---")
    except StopIteration:
        raise DocumentError(f"{name}: metadata header is not closed with '---'") from None

    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise DocumentError(f"{name}: bad metadata line {line!r} (expected 'key: value')")
        meta[key.strip()] = value.strip()
    return meta, "\n".join(lines[end + 1:]).strip()


def parse_document(text: str, source_path: str) -> Document:
    meta, body = _split_front_matter(text, source_path)

    missing = [f for f in REQUIRED_FIELDS if not meta.get(f)]
    if missing:
        raise DocumentError(f"{source_path}: missing metadata {missing}")
    if meta["document_type"] not in DOCUMENT_TYPES:
        raise DocumentError(f"{source_path}: unknown document_type {meta['document_type']!r}")
    if meta["access_level"] not in ACCESS_LEVELS:
        raise DocumentError(f"{source_path}: unknown access_level {meta['access_level']!r}")
    try:
        created = date.fromisoformat(meta["created_date"])
    except ValueError:
        raise DocumentError(f"{source_path}: created_date must be YYYY-MM-DD") from None
    if not body:
        raise DocumentError(f"{source_path}: document body is empty")

    extra = {k: v for k, v in meta.items() if k not in REQUIRED_FIELDS}
    return Document(
        doc_id=meta["doc_id"],
        title=meta["title"],
        document_type=meta["document_type"],
        department=meta["department"],
        access_level=meta["access_level"],
        created_date=created,
        body=body,
        source_path=source_path,
        extra=extra,
    )


def load_documents(directory: Path) -> list[Document]:
    """Load and validate every `*.md` file under `directory`, sorted by doc_id."""
    if not directory.is_dir():
        raise DocumentError(f"Documents directory not found: {directory}")

    documents: dict[str, Document] = {}
    for path in sorted(directory.rglob("*.md")):
        relative = path.relative_to(directory).as_posix()
        doc = parse_document(path.read_text(encoding="utf-8"), relative)
        if doc.doc_id in documents:
            raise DocumentError(
                f"{relative}: duplicate doc_id {doc.doc_id!r} "
                f"(also in {documents[doc.doc_id].source_path})"
            )
        documents[doc.doc_id] = doc
    return sorted(documents.values(), key=lambda d: d.doc_id)
