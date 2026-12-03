"""Unit tests for the vector store layer. No database and no model download:
both are faked or not called. Real-database tests: test_pgvector_integration.py."""
from datetime import date

import pytest

from app import config, vector_store
from app.chunking import chunk_document
from app.documents import Document
from app.errors import VectorStoreUnavailableError


def make_chunk(department="payments"):
    doc = Document(
        doc_id="INC-2026-099",
        title="Test incident",
        document_type="incident",
        department=department,
        access_level="confidential",
        created_date=date(2026, 8, 22),
        body="## Root cause\nThe pool was too small.",
        source_path="incidents/INC-2026-099.md",
        extra={"severity": "SEV2"},
    )
    return chunk_document(doc)[0]


def test_build_row_shape():
    chunk = make_chunk()
    row = vector_store.build_row(chunk, [0.1, 0.2])

    assert row["chunk_id"] == "INC-2026-099#root-cause-0"
    assert row["embedding"] == [0.1, 0.2]
    assert row["text"] == chunk.text
    assert row["created_date"] == "2026-08-22"
    assert row["access_level"] == "confidential"
    assert row["section"] == "Root cause"
    # Fields without their own column go to the JSONB `extra` column.
    assert row["extra"]["severity"] == "SEV2"
    assert "access_level" not in row["extra"]


def test_rows_are_grouped_by_department():
    groups = vector_store.group_by_department([make_chunk("payments"), make_chunk("cards")])
    assert set(groups) == {"payments", "cards"}


def test_schema_uses_configured_dimension_and_indexes():
    statements = " ".join(vector_store.schema_sql(384))
    assert "vector(384)" in statements
    assert "USING hnsw (embedding vector_cosine_ops)" in statements
    assert "USING gin (tsv)" in statements
    assert "setweight(to_tsvector('english', doc_id), 'A')" in statements


def test_database_errors_become_vector_store_errors():
    with pytest.raises(VectorStoreUnavailableError) as info:
        with vector_store.db_errors("ingest"):
            raise ConnectionError("network down")
    assert "ingest" in info.value.internal_detail
    assert info.value.status_code == 503
    assert "network down" not in info.value.public_message  # nothing internal leaks


def test_unreachable_database_is_a_vector_store_error(monkeypatch):
    monkeypatch.setattr(vector_store, "_pool", None)
    monkeypatch.setattr(config, "POSTGRES_HOST", "127.0.0.1")
    monkeypatch.setattr(config, "POSTGRES_PORT", 1)  # nothing listens there
    monkeypatch.setattr(config, "POSTGRES_CONNECT_TIMEOUT", 1)
    with pytest.raises(VectorStoreUnavailableError):
        vector_store.get_pool()
    assert vector_store._pool is None  # a failed open is not cached


class FakeModel:
    def __init__(self):
        self.calls = []

    def query_embed(self, texts):
        self.calls.append(("query", len(texts)))
        return [[1.0, 0.0] for _ in texts]

    def passage_embed(self, texts):
        self.calls.append(("passage", len(texts)))
        return [[0.0, 1.0] for _ in texts]


def test_embed_batches_and_uses_the_right_mode(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(vector_store, "_model", lambda: model)

    vectors = vector_store.embed([f"t{i}" for i in range(100)], "passage")
    assert len(vectors) == 100 and vectors[0] == [0.0, 1.0]
    assert model.calls == [("passage", 64), ("passage", 36)]

    assert vector_store.embed(["q"], "query") == [[1.0, 0.0]]
    assert model.calls[-1] == ("query", 1)
