import pytest
from fastapi.testclient import TestClient

from app import rate_limit
from app.analytics import datasets_for
from app.main import app
from app.rate_limit import RateLimiter
from app.rbac import Role


def test_incident_dataset_has_all_incidents_with_numbers():
    rows = datasets_for(Role.ANALYST)["incidents"]
    assert len(rows) == 12
    inc = next(r for r in rows if r["incident_id"] == "INC-2026-017")
    assert inc["failed_transactions"] == 64000
    assert inc["duration_minutes"] == 75
    assert inc["root_cause_category"] == "gateway_timeout"
    assert inc["payment_related"] is True


def test_dataset_respects_access_level():
    viewer_ids = {r["incident_id"] for r in datasets_for(Role.VIEWER)["incidents"]}
    assert "INC-2026-011" not in viewer_ids  # confidential
    assert len(viewer_ids) == 11


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(rate_limit, "limiter", RateLimiter(capacity=100, refill_per_minute=60))
    return TestClient(app)


def login(client, email, password):
    token = client.post("/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_viewer_cannot_run_analysis(client):
    headers = login(client, "viewer@assistant.example", "Viewer123!")
    assert client.post("/analytics/run", json={"code": "result = 1"}, headers=headers).status_code == 403
    assert client.get("/analytics/datasets", headers=headers).status_code == 403


def test_analyst_runs_the_evaluation_question(client):
    headers = login(client, "analyst@assistant.example", "Analyst123!")
    code = (
        "recent = incidents[incidents.payment_related & (incidents.created_date >= '2025-11-30')]\n"
        "result = recent.root_cause_category.value_counts()"
    )
    body = client.post("/analytics/run", json={"code": code}, headers=headers).json()
    assert body["ok"]
    counts = dict(map(tuple, body["result"]["rows"]))
    assert sum(counts.values()) == 8
    assert counts["gateway_timeout"] == 3


def test_blocked_code_is_400_with_reason(client):
    headers = login(client, "analyst@assistant.example", "Analyst123!")
    resp = client.post("/analytics/run", json={"code": "import os"}, headers=headers)
    assert resp.status_code == 400
    assert "import of 'os'" in resp.json()["detail"]


def test_datasets_endpoint_describes_columns(client):
    headers = login(client, "analyst@assistant.example", "Analyst123!")
    [info] = client.get("/analytics/datasets", headers=headers).json()
    assert info["name"] == "incidents" and info["rows"] == 12
    assert "failed_transactions" in info["columns"]
