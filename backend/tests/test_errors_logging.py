"""Tests for request ids, the error envelope, and structured log output."""
import json
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import rate_limit
from app.errors import GENERIC_ERROR, ToolTimeoutError, register_exception_handlers
from app.logging_config import ContextFilter, JsonFormatter, request_id_var, user_var
from app.main import app
from app.middleware import RequestContextMiddleware
from app.rate_limit import RateLimiter

VIEWER = {"email": "viewer@assistant.example", "password": "Viewer123!"}


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def viewer_headers(client: TestClient) -> dict[str, str]:
    token = client.post("/auth/login", json=VIEWER).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def assert_envelope(resp, status: int) -> dict:
    assert resp.status_code == status
    body = resp.json()
    assert "detail" in body
    assert body["request_id"] == resp.headers["X-Request-ID"]
    return body


# --- Request ids ------------------------------------------------------------

def test_every_response_gets_a_request_id(client: TestClient) -> None:
    resp = client.get("/health")
    assert len(resp.headers["X-Request-ID"]) == 16


def test_valid_incoming_request_id_is_echoed(client: TestClient) -> None:
    resp = client.get("/health", headers={"X-Request-ID": "trace-abc.123"})
    assert resp.headers["X-Request-ID"] == "trace-abc.123"


def test_unsafe_incoming_request_id_is_replaced(client: TestClient) -> None:
    resp = client.get("/health", headers={"X-Request-ID": "x" * 100})
    assert resp.headers["X-Request-ID"] != "x" * 100


# --- Error envelope -----------------------------------------------------------

def test_404_401_403_use_the_envelope(client: TestClient) -> None:
    assert_envelope(client.get("/no-such-route"), 404)
    assert_envelope(client.get("/auth/me"), 401)
    assert_envelope(client.get("/screens/admin", headers=viewer_headers(client)), 403)


def test_429_keeps_retry_after(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rate_limit, "limiter", RateLimiter(capacity=1, refill_per_minute=6))
    headers = viewer_headers(client)
    client.get("/screens/search", headers=headers)
    resp = client.get("/screens/search", headers=headers)
    assert_envelope(resp, 429)
    assert "Retry-After" in resp.headers


def test_invalid_body_returns_422_with_fields(client: TestClient) -> None:
    body = assert_envelope(client.post("/auth/login", json={"email": "a@b.c"}), 422)
    assert body["detail"] == "Invalid request."
    assert body["errors"] == [{"field": "password", "message": "Field required"}]


# --- Unhandled and dependency errors (test-only app) ---------------------------

@pytest.fixture
def failing_client() -> TestClient:
    test_app = FastAPI()
    register_exception_handlers(test_app)
    test_app.add_middleware(RequestContextMiddleware)

    @test_app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("database password is hunter2")

    @test_app.get("/slow-tool")
    async def slow_tool() -> None:
        raise ToolTimeoutError("analysis tool exceeded 30s")

    return TestClient(test_app)


def test_unhandled_error_is_generic_and_logged(
    failing_client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR):
        resp = failing_client.get("/boom")
    body = assert_envelope(resp, 500)
    assert body["detail"] == GENERIC_ERROR
    assert "hunter2" not in resp.text  # internals never reach the client
    record = next(r for r in caplog.records if r.getMessage() == "unhandled_error")
    assert record.exc_info is not None


def test_app_error_returns_its_safe_message(failing_client: TestClient) -> None:
    body = assert_envelope(failing_client.get("/slow-tool"), 504)
    assert body["detail"] == ToolTimeoutError.public_message
    assert "30s" not in body["detail"]


# --- Log format -------------------------------------------------------------

def test_json_formatter_includes_context_and_extras() -> None:
    request_id_var.set("req-1")
    user_var.set("viewer@assistant.example")
    record = logging.LogRecord("app.test", logging.INFO, __file__, 1, "tool_called", (), None)
    record.tool = "knowledge_search"
    ContextFilter().filter(record)

    line = json.loads(JsonFormatter().format(record))

    assert line["event"] == "tool_called"
    assert line["request_id"] == "req-1"
    assert line["user"] == "viewer@assistant.example"
    assert line["tool"] == "knowledge_search"
