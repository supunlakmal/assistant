"""Search tests with a fake in-memory Pinecone (no network).

The fake index evaluates the metadata filters it receives ($in, $gte, $and), so
these tests check real behaviour: a viewer's search never returns confidential
records because the filter sent to the store excludes them.
"""
import asyncio
import time
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app import rate_limit, search, vector_store
from app.errors import VectorStoreUnavailableError
from app.main import app
from app.rate_limit import RateLimiter
from app.rbac import Role
from app.search import SearchRequest, build_filter, merge_matches, select_namespaces, weight_vectors

RECORDS = {
    "payments": [
        ("INC-2026-017#root-cause-0", "internal", "incident", 20260822, 0.9),
        ("INC-2026-011#root-cause-0", "confidential", "incident", 20260519, 0.95),
        ("INC-2025-009#root-cause-0", "internal", "incident", 20250618, 0.8),
        ("RB-004#steps-0", "internal", "runbook", 20260120, 0.85),
    ],
    "security": [
        ("POL-001#ai-assistants-0", "confidential", "policy", 20250301, 0.7),
    ],
    "customer_service": [
        ("POL-005#overview-0", "public", "policy", 20250401, 0.6),
    ],
}


def matches_filter(md: dict, flt: dict) -> bool:
    if "$and" in flt:
        return all(matches_filter(md, f) for f in flt["$and"])
    for key, cond in flt.items():
        if "$in" in cond and md[key] not in cond["$in"]:
            return False
        if "$gte" in cond and not md[key] >= cond["$gte"]:
            return False
    return True


class FakeIndex:
    def __init__(self):
        self.queries = []

    def describe_index_stats(self):
        class Stats:
            namespaces = {ns: object() for ns in RECORDS}
        return Stats()

    def query(self, namespace, vector, sparse_vector, top_k, filter, include_metadata):
        self.queries.append({"namespace": namespace, "filter": filter, "vector": vector,
                             "sparse": sparse_vector})
        matches = []
        for chunk_id, level, dtype, created, score in RECORDS[namespace]:
            doc_id, section = chunk_id.split("#")
            md = {"doc_id": doc_id, "title": doc_id, "section": section, "document_type": dtype,
                  "department": namespace, "access_level": level, "created_date": str(created),
                  "created_date_num": created, "source_path": f"{doc_id}.md", "text": f"text of {chunk_id}"}
            if matches_filter(md, filter):
                matches.append({"id": chunk_id, "score": score, "metadata": md})
        return {"matches": sorted(matches, key=lambda m: -m["score"])[:top_k]}


@pytest.fixture
def fake_store(monkeypatch):
    index = FakeIndex()
    monkeypatch.setattr(vector_store, "get_client_and_index", lambda: (object(), index))
    monkeypatch.setattr(
        vector_store, "embed",
        lambda pc, texts, input_type: ([[1.0, 2.0]], [{"indices": [7], "values": [4.0]}]),
    )
    monkeypatch.setattr(search, "_namespaces", None)
    return index


def ids(response) -> list[str]:
    return [r.doc_id for r in response.results]


# --- pure helpers -----------------------------------------------------------

def test_filter_always_limits_access_level():
    assert build_filter(Role.VIEWER, SearchRequest(query="x y")) == {
        "access_level": {"$in": ["public", "internal"]}
    }
    assert "confidential" in build_filter(Role.ANALYST, SearchRequest(query="x y"))["access_level"]["$in"]


def test_filter_combines_type_and_date():
    flt = build_filter(
        Role.ADMIN,
        SearchRequest(query="x y", document_types=["incident"], created_after=date(2025, 11, 30)),
    )
    assert flt["$and"][1:] == [
        {"document_type": {"$in": ["incident"]}},
        {"created_date_num": {"$gte": 20251130}},
    ]


def test_weight_vectors():
    dense, sparse = weight_vectors([1.0, 2.0], {"indices": [3], "values": [10.0]}, alpha=0.25)
    assert dense == [0.25, 0.5]
    assert sparse == {"indices": [3], "values": [7.5]}


def test_select_namespaces():
    assert select_namespaces(["a", "b", "c"], None) == ["a", "b", "c"]
    assert select_namespaces(["a", "b", "c"], ["c", "zzz"]) == ["c"]


def test_merge_sorts_across_namespaces_and_truncates():
    merged = merge_matches(
        [[{"id": "A#s-0", "score": 0.5, "metadata": {"doc_id": "A"}}],
         [{"id": "B#s-0", "score": 0.9, "metadata": {"doc_id": "B"}},
          {"id": "C#s-0", "score": 0.1, "metadata": {"doc_id": "C"}}]],
        top_k=2,
    )
    assert [r.doc_id for r in merged] == ["B", "A"]


def test_merge_drops_zero_scores():
    merged = merge_matches([[{"id": "A#s-0", "score": 0.0, "metadata": {"doc_id": "A"}}]], top_k=5)
    assert merged == []


def test_request_validation():
    with pytest.raises(ValueError):
        SearchRequest(query="   ")
    with pytest.raises(ValueError):
        SearchRequest(query="ok query", document_types=["memo"])
    with pytest.raises(ValueError):
        SearchRequest(query="ok query", alpha=1.5)


# --- search against the fake store -----------------------------------------

def test_viewer_never_gets_confidential(fake_store):
    resp = asyncio.run(search.search(Role.VIEWER, SearchRequest(query="fraud rule", top_k=20)))
    assert "INC-2026-011" not in ids(resp)
    assert "POL-001" not in ids(resp)
    assert {r.access_level for r in resp.results} <= {"public", "internal"}
    assert resp.access_levels == ["public", "internal"]


def test_analyst_sees_confidential(fake_store):
    resp = asyncio.run(search.search(Role.ANALYST, SearchRequest(query="fraud rule", top_k=20)))
    assert ids(resp)[0] == "INC-2026-011"  # highest score overall
    assert "POL-001" in ids(resp)


def test_all_namespaces_queried_and_vectors_weighted(fake_store):
    asyncio.run(search.search(Role.ADMIN, SearchRequest(query="payment outage", alpha=0.5)))
    assert {q["namespace"] for q in fake_store.queries} == set(RECORDS)
    assert fake_store.queries[0]["vector"] == [0.5, 1.0]
    assert fake_store.queries[0]["sparse"]["values"] == [2.0]


def test_department_and_date_filters(fake_store):
    resp = asyncio.run(search.search(
        Role.ADMIN,
        SearchRequest(query="payment outage", departments=["payments"], created_after=date(2025, 11, 30),
                      document_types=["incident"], top_k=20),
    ))
    assert {q["namespace"] for q in fake_store.queries} == {"payments"}
    assert ids(resp) == ["INC-2026-011", "INC-2026-017"]  # INC-2025-009 is too old, RB-004 not an incident


def test_unknown_department_returns_nothing(fake_store):
    resp = asyncio.run(search.search(Role.ADMIN, SearchRequest(query="anything", departments=["nope"])))
    assert resp.results == []


def test_store_failure_becomes_vector_store_error(fake_store, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("pinecone down")
    monkeypatch.setattr(fake_store, "query", broken)
    with pytest.raises(VectorStoreUnavailableError):
        asyncio.run(search.search(Role.ADMIN, SearchRequest(query="anything")))


def test_timeout_becomes_vector_store_error(fake_store, monkeypatch):
    monkeypatch.setattr(search.config, "SEARCH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(fake_store, "query", lambda *a, **k: time.sleep(0.3) or {"matches": []})
    with pytest.raises(VectorStoreUnavailableError) as info:
        asyncio.run(search.search(Role.ADMIN, SearchRequest(query="anything")))
    assert "timed out" in info.value.internal_detail


# --- API --------------------------------------------------------------------

def login(client, email, password):
    token = client.post("/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(rate_limit, "limiter", RateLimiter(capacity=100, refill_per_minute=60))
    return TestClient(app)


def test_api_search_as_viewer(client, fake_store):
    headers = login(client, "viewer@assistant.example", "Viewer123!")
    resp = client.post("/search", json={"query": "fraud rule", "top_k": 20}, headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["access_levels"] == ["public", "internal"]
    assert all(r["access_level"] != "confidential" for r in body["results"])
    assert body["results"][0]["text"].startswith("text of")


def test_api_search_requires_login(client):
    assert client.post("/search", json={"query": "anything"}).status_code == 401


def test_api_invalid_request(client):
    headers = login(client, "viewer@assistant.example", "Viewer123!")
    resp = client.post("/search", json={"query": "x", "alpha": 3}, headers=headers)
    assert resp.status_code == 422
    assert {e["field"] for e in resp.json()["errors"]} == {"query", "alpha"}


def test_api_store_down_is_safe_503(client, fake_store, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("secret internal hostname")
    monkeypatch.setattr(fake_store, "query", broken)
    headers = login(client, "viewer@assistant.example", "Viewer123!")
    resp = client.post("/search", json={"query": "anything"}, headers=headers)
    assert resp.status_code == 503
    assert "secret" not in resp.text
    assert resp.json()["request_id"]
