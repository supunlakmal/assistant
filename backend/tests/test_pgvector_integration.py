"""Integration tests against a real PostgreSQL + pgvector (the docker compose `db`).

They use a separate database, `assistant_test`, so the real knowledge base is
never touched, and a fake embedding model (words hashed into a vector), so no
model is downloaded. What they prove is the SQL itself: the access filter,
keyword search, the other filters and idempotent ingestion.

Skipped when no database is reachable (start one with `docker compose up -d db`),
unless REQUIRE_DB_TESTS=1, which CI sets so they can't be skipped silently there.
"""
import asyncio
import hashlib
import math
import os
from datetime import date

import pytest

from app import config, search, vector_store
from app.chunking import chunk_document
from app.documents import Document
from app.rbac import Role
from app.search import SearchRequest

TEST_DB = "assistant_test"


def fake_embed(texts, input_type):
    """Bag of words hashed into EMBEDDING_DIMENSION buckets, normalised: texts that
    share words get similar vectors, which is all these tests need."""
    out = []
    for text in texts:
        v = [0.0] * config.EMBEDDING_DIMENSION
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % len(v)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / norm for x in v])
    return out


def doc(doc_id, level, department, created, body, doc_type="incident"):
    return Document(doc_id=doc_id, title=f"Doc {doc_id}", document_type=doc_type, department=department,
                    access_level=level, created_date=created, body=body,
                    source_path=f"{doc_id}.md", extra={})


DOCS = [
    doc("INC-9001", "confidential", "payments", date(2026, 5, 19),
        "## Root cause\nThe fraud rule threshold was entered wrongly and declined card payments."),
    doc("INC-9002", "internal", "payments", date(2026, 8, 1),
        "## Root cause\nThe payment switch connection pool was exhausted during peak load."),
    doc("RB-9003", "internal", "infrastructure", date(2025, 1, 10),
        "## Steps\nRestart the service and increase the connection pool size.", doc_type="runbook"),
    doc("POL-9004", "public", "customer_service", date(2025, 2, 1),
        "## Overview\nCustomers can dispute a card payment within 60 days.", doc_type="policy"),
]


def _connect(dbname):
    import psycopg

    return psycopg.connect(host=config.POSTGRES_HOST, port=config.POSTGRES_PORT, dbname=dbname,
                           user=config.POSTGRES_USER, password=config.POSTGRES_PASSWORD,
                           connect_timeout=3, autocommit=True)


@pytest.fixture(scope="module")
def test_database():
    try:
        with _connect(config.POSTGRES_DB) as conn:
            if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)).fetchone():
                conn.execute(f"CREATE DATABASE {TEST_DB}")
    except Exception as exc:
        if os.getenv("REQUIRE_DB_TESTS") == "1":
            raise
        pytest.skip(f"no PostgreSQL reachable ({exc.__class__.__name__}); run: docker compose up -d db")
    return TEST_DB


@pytest.fixture
def db(test_database, monkeypatch):
    vector_store.close_pool()
    monkeypatch.setattr(config, "POSTGRES_DB", test_database)
    monkeypatch.setattr(vector_store, "embed", fake_embed)
    with _connect(test_database) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks")
    chunks = [c for d in DOCS for c in chunk_document(d)]
    report = vector_store.ingest(chunks)
    yield report
    vector_store.close_pool()  # the next test (or the app) opens a pool on the real database


def run(role, **kwargs):
    return asyncio.run(search.search(role, SearchRequest(**kwargs)))


def doc_ids(resp):
    return {r.doc_id for r in resp.results}


def test_ingest_stores_every_chunk_once(db):
    assert vector_store.stats() == {"customer_service": 1, "infrastructure": 1, "payments": 2}
    chunks = [c for d in DOCS for c in chunk_document(d)]
    vector_store.ingest(chunks)  # again: overwrites, no duplicates
    assert sum(vector_store.stats().values()) == 4


def test_ingest_prunes_rows_that_are_gone(db):
    chunks = [c for d in DOCS[1:] for c in chunk_document(d)]
    report = vector_store.ingest(chunks)
    assert report["payments"]["deleted"] == 1
    assert vector_store.stats()["payments"] == 1


@pytest.mark.parametrize("alpha", [0.0, 0.7, 1.0])
def test_viewer_never_gets_confidential_rows(db, alpha):
    resp = run(Role.VIEWER, query="fraud rule threshold declined card payments", top_k=20, alpha=alpha)
    assert "INC-9001" not in doc_ids(resp)
    assert {r.access_level for r in resp.results} <= {"public", "internal"}


def test_analyst_finds_the_confidential_incident_first(db):
    resp = run(Role.ANALYST, query="fraud rule threshold declined card payments", top_k=3)
    assert resp.results[0].doc_id == "INC-9001"


def test_keyword_search_finds_shared_words_only(db):
    resp = run(Role.ADMIN, query="connection pool exhausted", top_k=20, alpha=0.0)
    assert doc_ids(resp) == {"INC-9002", "RB-9003"}  # the only two that mention a connection pool


def test_keyword_search_matches_document_ids(db):
    # The id is not in the chunk text; it is indexed from the doc_id column.
    resp = run(Role.ADMIN, query="What happened in RB-9003?", top_k=1, alpha=0.0)
    assert resp.results[0].doc_id == "RB-9003"


def test_named_id_is_found_first_and_still_filtered(db):
    resp = run(Role.ANALYST, query="Tell me about INC-9002 details", top_k=3)
    assert resp.results[0].doc_id == "INC-9002"
    resp = run(Role.VIEWER, query="What happened in INC-9001?", top_k=20)
    assert "INC-9001" not in doc_ids(resp)


def test_department_type_and_date_filters(db):
    resp = run(Role.ADMIN, query="connection pool", top_k=20, departments=["payments"])
    assert doc_ids(resp) <= {"INC-9001", "INC-9002"}
    resp = run(Role.ADMIN, query="connection pool", top_k=20, document_types=["runbook"])
    assert doc_ids(resp) == {"RB-9003"}
    resp = run(Role.ADMIN, query="card payment", top_k=20, created_after=date(2026, 6, 1))
    assert doc_ids(resp) == {"INC-9002"}
