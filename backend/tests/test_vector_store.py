"""Unit tests for the Pinecone layer. No network: Pinecone is faked or not called."""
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


def test_build_record_shape():
    chunk = make_chunk()
    sparse = {"indices": [1, 2], "values": [0.5, 0.7]}
    record = vector_store.build_record(chunk, [0.1, 0.2], sparse)

    assert record["id"] == "INC-2026-099#root-cause-0"
    assert record["values"] == [0.1, 0.2]
    assert record["sparse_values"] == sparse
    md = record["metadata"]
    assert md["text"] == chunk.text
    assert md["created_date"] == "2026-08-22"
    assert md["created_date_num"] == 20260822
    assert md["access_level"] == "confidential"
    assert md["severity"] == "SEV2"
    assert md["section"] == "Root cause"


def test_records_are_grouped_by_department_namespace():
    groups = vector_store.group_by_namespace([make_chunk("payments"), make_chunk("cards")])
    assert set(groups) == {"payments", "cards"}


def test_missing_api_key_is_a_vector_store_error(monkeypatch):
    monkeypatch.setattr(config, "PINECONE_API_KEY", None)
    with pytest.raises(VectorStoreUnavailableError) as info:
        vector_store.get_client()
    assert "PINECONE_API_KEY" in info.value.internal_detail
    assert info.value.status_code == 503


def test_sdk_errors_become_vector_store_errors():
    with pytest.raises(VectorStoreUnavailableError) as info:
        with vector_store.pinecone_errors("upsert"):
            raise ConnectionError("network down")
    assert "upsert" in info.value.internal_detail
    assert "network down" not in info.value.public_message  # nothing internal leaks


class FakeInference:
    def __init__(self):
        self.calls = []

    def embed(self, model, inputs, parameters):
        self.calls.append((model, len(inputs), parameters["input_type"]))

        class Result:
            pass

        r = Result()
        if model == config.PINECONE_SPARSE_MODEL:
            r.data = [{"sparse_indices": [i], "sparse_values": [1.0]} for i, _ in enumerate(inputs)]
        else:
            r.data = [{"values": [float(i)]} for i, _ in enumerate(inputs)]
        return r


def test_embed_batches_and_returns_both_vectors():
    class FakePC:
        inference = FakeInference()

    pc = FakePC()
    dense, sparse = vector_store.embed(pc, [f"t{i}" for i in range(100)], "passage")
    assert len(dense) == len(sparse) == 100
    # 100 inputs -> 2 batches (96 + 4), each embedded densely and sparsely.
    assert [n for _, n, _ in pc.inference.calls] == [96, 96, 4, 4]
    assert all(kind == "passage" for _, _, kind in pc.inference.calls)
