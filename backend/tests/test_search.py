"""Search tests with a fake database (no network).

The fake applies the filter parameters it receives (access levels, types,
departments, date) the way the SQL WHERE clause does, so these tests check real
behaviour: a viewer's search never returns confidential rows because the
parameters sent to the database exclude them. The same rules are checked against
a real PostgreSQL in test_pgvector_integration.py.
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
from app.search import SearchRequest, build_filter, fuse

# chunk_id, access level, type, department, created, meaning score, keyword score (0 = no shared words)
ROWS = [
    ("INC-2026-017#root-cause-0", "internal", "incident", "payments", date(2026, 8, 22), 0.90, 0.5),
    ("INC-2026-011#root-cause-0", "confidential", "incident", "payments", date(2026, 5, 19), 0.95, 0.9),
    ("INC-2025-009#root-cause-0", "internal", "incident", "payments", date(2025, 6, 18), 0.80, 0.0),
    ("RB-004#steps-0", "internal", "runbook", "payments", date(2026, 1, 20), 0.85, 0.7),
    ("POL-001#ai-assistants-0", "confidential", "policy", "security", date(2025, 3, 1), 0.70, 0.0),
    ("POL-005#overview-0", "public", "policy", "customer_service", date(2025, 4, 1), 0.60, 0.2),
]


def allowed(row, params) -> bool:
    _, level, dtype, dept, created, _, _ = row
    return (level in params["access_levels"]
            and dtype in params.get("document_types", [dtype])
            and dept in params.get("departments", [dept])
            and created >= params.get("created_after", date.min))


class FakeDB:
    def __init__(self):
        self.calls = []

    def fetch(self, action, sql, params, iterative_scan=False):
        self.calls.append({"action": action, "sql": sql, "params": params})
        if action == "id_lookup":
            hits = [r for r in ROWS if allowed(r, params) and r[0].split("#")[0] in params["doc_ids"]]
        else:
            score_at = 5 if action == "meaning_search" else 6
            hits = [r for r in ROWS if allowed(r, params) and r[score_at] > 0]
            hits.sort(key=lambda r: -r[score_at])
        return [
            {"chunk_id": r[0], "doc_id": r[0].split("#")[0], "title": r[0], "section": r[0].split("#")[1],
             "document_type": r[2], "department": r[3], "access_level": r[1], "created_date": r[4],
             "source_path": f"{r[0].split('#')[0]}.md", "text": f"text of {r[0]}"}
            for r in hits[:params["limit"]]
        ]


@pytest.fixture
def fake_db(monkeypatch):
    db = FakeDB()
    monkeypatch.setattr(search, "_fetch", db.fetch)
    monkeypatch.setattr(vector_store, "embed", lambda texts, input_type: [[0.1, 0.2, 0.3]])
    return db


def ids(response) -> list[str]:
    return [r.doc_id for r in response.results]


def row(chunk_id):
    return {"chunk_id": chunk_id, "doc_id": chunk_id.split("#")[0], "title": "t", "section": "s",
            "document_type": "incident", "department": "payments", "access_level": "internal",
            "created_date": date(2026, 1, 1), "source_path": "p.md", "text": "x"}


# --- pure helpers -----------------------------------------------------------

def test_filter_always_limits_access_level():
    where, params = build_filter(Role.VIEWER, SearchRequest(query="x y"))
    assert where == "access_level = ANY(%(access_levels)s)"
    assert params == {"access_levels": ["public", "internal"]}
    assert "confidential" in build_filter(Role.ANALYST, SearchRequest(query="x y"))[1]["access_levels"]


def test_filter_combines_type_department_and_date():
    where, params = build_filter(
        Role.ADMIN,
        SearchRequest(query="x y", document_types=["incident"], departments=["payments"],
                      created_after=date(2025, 11, 30)),
    )
    assert where.startswith("access_level = ANY(%(access_levels)s) AND ")
    assert "document_type = ANY(%(document_types)s)" in where
    assert "department = ANY(%(departments)s)" in where
    assert "created_date >= %(created_after)s" in where
    assert params["created_after"] == date(2025, 11, 30)


def test_filter_never_puts_request_text_in_the_sql():
    where, params = build_filter(Role.VIEWER, SearchRequest(query="x y", departments=["x' OR '1'='1"]))
    assert "OR '1'" not in where  # the value travels as a parameter, not as SQL
    assert params["departments"] == ["x' OR '1'='1"]


def test_fuse_rewards_rows_found_by_both_searches():
    meaning = [row("A#s-0"), row("B#s-0")]
    keywords = [row("B#s-0"), row("C#s-0")]
    fused = fuse(meaning, keywords, alpha=0.5, top_k=3)
    assert [r.doc_id for r in fused] == ["B", "A", "C"]  # B is in both lists


def test_fuse_alpha_extremes_use_one_list_only():
    meaning, keywords = [row("A#s-0")], [row("B#s-0")]
    assert [r.doc_id for r in fuse(meaning, keywords, alpha=1.0, top_k=5)] == ["A"]
    assert [r.doc_id for r in fuse(meaning, keywords, alpha=0.0, top_k=5)] == ["B"]


def test_fuse_scores_are_scaled_and_truncated():
    fused = fuse([row("A#s-0"), row("B#s-0")], [row("A#s-0")], alpha=0.7, top_k=1)
    assert len(fused) == 1
    assert fused[0].score == 1.0  # rank 1 in both lists
    assert fused[0].created_date == "2026-01-01"


def test_named_doc_ids():
    assert search.named_doc_ids("What happened in inc-2026-011 and RB-004? INC-2026-011") == [
        "INC-2026-011", "RB-004"]
    assert search.named_doc_ids("payment outage in 2026") == []


def test_fuse_puts_named_documents_first():
    meaning = [row("A#s-0"), row("B#s-0")]
    fused = fuse(meaning, meaning, alpha=0.7, top_k=3, named=[row("C#s-0")])
    assert [r.doc_id for r in fused] == ["C", "A", "B"]
    assert fused[0].score == 1.0  # bonus only: C was in neither ranked list


def test_request_validation():
    with pytest.raises(ValueError):
        SearchRequest(query="   ")
    with pytest.raises(ValueError):
        SearchRequest(query="ok query", document_types=["memo"])
    with pytest.raises(ValueError):
        SearchRequest(query="ok query", alpha=1.5)


# --- search against the fake database --------------------------------------

def test_viewer_never_gets_confidential(fake_db):
    resp = asyncio.run(search.search(Role.VIEWER, SearchRequest(query="fraud rule", top_k=20)))
    assert "INC-2026-011" not in ids(resp)
    assert "POL-001" not in ids(resp)
    assert {r.access_level for r in resp.results} <= {"public", "internal"}
    assert resp.access_levels == ["public", "internal"]
    assert all(c["params"]["access_levels"] == ["public", "internal"] for c in fake_db.calls)


def test_analyst_sees_confidential(fake_db):
    resp = asyncio.run(search.search(Role.ANALYST, SearchRequest(query="fraud rule", top_k=20)))
    assert ids(resp)[0] == "INC-2026-011"  # best in both lists
    assert "POL-001" in ids(resp)


def test_both_searches_run_with_the_same_filter(fake_db):
    asyncio.run(search.search(Role.ADMIN, SearchRequest(query="payment outage", alpha=0.5)))
    assert {c["action"] for c in fake_db.calls} == {"meaning_search", "keyword_search"}
    meaning = next(c for c in fake_db.calls if c["action"] == "meaning_search")
    keyword = next(c for c in fake_db.calls if c["action"] == "keyword_search")
    assert meaning["params"]["access_levels"] == keyword["params"]["access_levels"]
    assert "<=>" in meaning["sql"] and "ts_rank_cd" in keyword["sql"]
    assert keyword["params"]["text"] == "payment outage"


def test_alpha_one_skips_keyword_search(fake_db):
    asyncio.run(search.search(Role.ADMIN, SearchRequest(query="payment outage", alpha=1.0)))
    assert {c["action"] for c in fake_db.calls} == {"meaning_search"}


def test_named_document_comes_first_but_respects_access(fake_db):
    resp = asyncio.run(search.search(Role.ADMIN, SearchRequest(query="what is in POL-005?", top_k=3)))
    assert ids(resp)[0] == "POL-005"  # lowest meaning and keyword scores, but named
    fake_db.calls.clear()
    resp = asyncio.run(search.search(Role.VIEWER, SearchRequest(query="what happened in INC-2026-011?")))
    assert "INC-2026-011" not in ids(resp)  # named, but the viewer may not see it
    lookup = next(c for c in fake_db.calls if c["action"] == "id_lookup")
    assert lookup["params"]["doc_ids"] == ["INC-2026-011"]
    assert lookup["params"]["access_levels"] == ["public", "internal"]


def test_department_and_date_filters(fake_db):
    resp = asyncio.run(search.search(
        Role.ADMIN,
        SearchRequest(query="payment outage", departments=["payments"], created_after=date(2025, 11, 30),
                      document_types=["incident"], top_k=20),
    ))
    assert ids(resp) == ["INC-2026-011", "INC-2026-017"]  # INC-2025-009 is too old, RB-004 not an incident


def test_unknown_department_returns_nothing(fake_db):
    resp = asyncio.run(search.search(Role.ADMIN, SearchRequest(query="anything", departments=["nope"])))
    assert resp.results == []


def test_store_failure_becomes_vector_store_error(fake_db, monkeypatch):
    def broken(*args, **kwargs):
        with vector_store.db_errors("meaning_search"):
            raise ConnectionError("database down")
    monkeypatch.setattr(search, "_fetch", broken)
    with pytest.raises(VectorStoreUnavailableError):
        asyncio.run(search.search(Role.ADMIN, SearchRequest(query="anything")))


def test_timeout_becomes_vector_store_error(fake_db, monkeypatch):
    monkeypatch.setattr(search.config, "SEARCH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(search, "_fetch", lambda *a, **k: time.sleep(0.3) or [])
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


def test_api_search_as_viewer(client, fake_db):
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


def test_api_store_down_is_safe_503(client, fake_db, monkeypatch):
    def broken(*args, **kwargs):
        with vector_store.db_errors("keyword_search"):
            raise ConnectionError("secret internal hostname")
    monkeypatch.setattr(search, "_fetch", broken)
    headers = login(client, "viewer@assistant.example", "Viewer123!")
    resp = client.post("/search", json={"query": "anything"}, headers=headers)
    assert resp.status_code == 503
    assert "secret" not in resp.text
    assert resp.json()["request_id"]
