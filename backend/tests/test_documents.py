"""Tests for the document loader and the mock document corpus."""
from collections import Counter
from datetime import date

import pytest

from app.config import DOCUMENTS_DIR
from app.documents import (
    ACCESS_LEVELS,
    DOCUMENT_TYPES,
    DocumentError,
    load_documents,
    parse_document,
)

VALID = """---
doc_id: T-1
title: Test
document_type: runbook
department: payments
access_level: internal
created_date: 2026-01-02
service: payment-switch
---
# Body
"""


def test_parse_valid_document() -> None:
    doc = parse_document(VALID, "runbooks/T-1.md")
    assert doc.doc_id == "T-1"
    assert doc.created_date == date(2026, 1, 2)
    assert doc.extra == {"service": "payment-switch"}
    assert doc.metadata()["created_date"] == "2026-01-02"
    assert doc.body == "# Body"


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        (VALID.replace("---\n", "", 1), "must start with"),
        (VALID.replace("doc_id: T-1\n", ""), "missing metadata ['doc_id']"),
        (VALID.replace("runbook", "memo"), "unknown document_type"),
        (VALID.replace("internal", "secret"), "unknown access_level"),
        (VALID.replace("2026-01-02", "02/01/2026"), "YYYY-MM-DD"),
        (VALID.replace("# Body\n", ""), "body is empty"),
    ],
)
def test_parse_rejects_bad_documents(broken: str, message: str) -> None:
    with pytest.raises(DocumentError, match=message.replace("[", r"\[").replace("]", r"\]")):
        parse_document(broken, "bad.md")


def test_duplicate_ids_are_rejected(tmp_path) -> None:
    (tmp_path / "a.md").write_text(VALID, encoding="utf-8")
    (tmp_path / "b.md").write_text(VALID, encoding="utf-8")
    with pytest.raises(DocumentError, match="duplicate doc_id"):
        load_documents(tmp_path)


# --- The mock corpus in data/documents ---------------------------------------

@pytest.fixture(scope="module")
def corpus():
    return load_documents(DOCUMENTS_DIR)


def test_corpus_loads_and_covers_every_type_and_access_level(corpus) -> None:
    assert len(corpus) >= 30
    assert {d.document_type for d in corpus} == DOCUMENT_TYPES
    assert {d.access_level for d in corpus} == set(ACCESS_LEVELS)


def test_corpus_supports_the_payment_outage_question(corpus) -> None:
    """The assignment's RLM example: payment outages in the last year.

    Reference date is 2026-11-30, so "last year" is from 2025-11-30.
    """
    recent_payment_incidents = [
        d for d in corpus
        if d.document_type == "incident"
        and d.department == "payments"
        and d.created_date >= date(2025, 11, 30)
    ]
    assert len(recent_payment_incidents) == 8
    # Older incidents exist too, so date filtering actually matters.
    assert any(d.document_type == "incident" and d.created_date < date(2025, 11, 30) for d in corpus)


def test_every_incident_has_service_and_severity(corpus) -> None:
    for doc in corpus:
        if doc.document_type == "incident":
            assert {"service", "severity"} <= doc.extra.keys(), doc.doc_id


def test_corpus_ids_match_file_names(corpus) -> None:
    for doc in corpus:
        assert doc.source_path.endswith(f"{doc.doc_id}.md"), doc.source_path


def test_corpus_counts(corpus) -> None:
    counts = Counter(d.document_type for d in corpus)
    assert counts["incident"] == 12
