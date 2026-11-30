"""Tests for the per-user token-bucket rate limiter."""
import pytest
from fastapi.testclient import TestClient

from app import rate_limit
from app.main import app
from app.rate_limit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def limiter(clock: FakeClock) -> RateLimiter:
    # Capacity 3, refill 60/min = 1 token per second.
    return RateLimiter(capacity=3, refill_per_minute=60, clock=clock)


def test_allows_burst_up_to_capacity_then_rejects(limiter: RateLimiter) -> None:
    assert [limiter.try_consume("a")[0] for _ in range(3)] == [True, True, True]
    allowed, retry_after = limiter.try_consume("a")
    assert not allowed
    assert retry_after == pytest.approx(1.0)  # one token per second


def test_refills_over_time(limiter: RateLimiter, clock: FakeClock) -> None:
    for _ in range(3):
        limiter.try_consume("a")
    clock.advance(0.5)
    assert limiter.try_consume("a") == (False, pytest.approx(0.5))
    clock.advance(0.5)
    assert limiter.try_consume("a")[0]


def test_never_exceeds_capacity(limiter: RateLimiter, clock: FakeClock) -> None:
    clock.advance(1_000)
    assert limiter.remaining("a") == 3


def test_users_have_separate_buckets(limiter: RateLimiter) -> None:
    for _ in range(3):
        limiter.try_consume("a")
    assert not limiter.try_consume("a")[0]
    assert limiter.try_consume("b")[0]


def test_remaining_does_not_consume(limiter: RateLimiter) -> None:
    limiter.try_consume("a")
    assert limiter.remaining("a") == 2
    assert limiter.remaining("a") == 2


def test_api_returns_429_with_retry_after(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    monkeypatch.setattr(
        rate_limit, "limiter", RateLimiter(capacity=2, refill_per_minute=6, clock=clock)
    )
    client = TestClient(app)
    token = client.post(
        "/auth/login",
        json={"email": "viewer@assistant.example", "password": "Viewer123!"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/screens/search", headers=headers).status_code == 200
    assert client.get("/screens/search", headers=headers).status_code == 200
    resp = client.get("/screens/search", headers=headers)
    assert resp.status_code == 429
    assert resp.headers["Retry-After"] == "10"  # 6/min = one token every 10 s

    # A forbidden call is rejected by RBAC before it can spend a token.
    clock.advance(10)
    assert client.get("/screens/admin", headers=headers).status_code == 403
    assert client.get("/auth/rate-limit", headers=headers).json()["remaining"] == 1
