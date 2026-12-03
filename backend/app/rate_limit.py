"""Per-user token-bucket rate limiting.

Each user has a bucket holding up to `capacity` tokens that refills continuously
at `refill_rate` tokens/second. Every limited request costs one token; an empty
bucket means HTTP 429 with a `Retry-After` header. This allows short bursts (up
to `capacity`) while capping the long-run rate at `refill_rate`.

Trade-off: buckets live in process memory. That is correct for a single uvicorn
worker; with several workers or replicas each would keep its own buckets, so a
shared store (e.g. Redis) would be needed.

Design patterns:
- Token bucket: allows short bursts, caps the long-run rate.
- Dependency injection + factory: `rate_limited(permission)` builds a
  dependency that checks the permission and then takes a token.
"""
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.auth import User, current_user, require_permission
from app.config import RATE_LIMIT_CAPACITY, RATE_LIMIT_REFILL_PER_MINUTE
from app.rbac import Permission


@dataclass
class TokenBucket:
    capacity: float
    refill_rate: float  # tokens per second
    tokens: float
    updated_at: float

    def _refill(self, now: float) -> None:
        # Refill lazily from the elapsed time, so no background task is needed.
        elapsed = max(0.0, now - self.updated_at)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.updated_at = now

    def try_consume(self, now: float, cost: float = 1.0) -> tuple[bool, float]:
        """Take `cost` tokens if available. Returns (allowed, seconds until allowed)."""
        self._refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0
        return False, (cost - self.tokens) / self.refill_rate

    def peek(self, now: float) -> float:
        """Tokens currently available, without consuming any."""
        self._refill(now)
        return self.tokens


class RateLimiter:
    """Holds one bucket per user key.

    No lock is needed: `try_consume` never awaits and is only called from async
    dependencies (which run on the event loop, not in FastAPI's thread pool), so
    two requests cannot interleave between the check and the decrement.
    """

    def __init__(
        self,
        capacity: float,
        refill_per_minute: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.capacity = capacity
        self.refill_rate = refill_per_minute / 60.0
        self._clock = clock
        self._buckets: dict[str, TokenBucket] = {}

    def _bucket(self, key: str) -> TokenBucket:
        if key not in self._buckets:  # new users start with a full bucket
            self._buckets[key] = TokenBucket(
                self.capacity, self.refill_rate, self.capacity, self._clock()
            )
        return self._buckets[key]

    def try_consume(self, key: str) -> tuple[bool, float]:
        return self._bucket(key).try_consume(self._clock())

    def remaining(self, key: str) -> float:
        return self._bucket(key).peek(self._clock())


log = logging.getLogger(__name__)
limiter = RateLimiter(RATE_LIMIT_CAPACITY, RATE_LIMIT_REFILL_PER_MINUTE)


def _enforce(user: User) -> None:
    allowed, retry_after = limiter.try_consume(user.email)
    if not allowed:
        wait = max(1, math.ceil(retry_after))
        log.warning("rate_limited", extra={"retry_after_s": wait})
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"Rate limit reached. Try again in {wait} s.",
            headers={"Retry-After": str(wait)},
        )


def rate_limited(permission: Permission) -> Callable[..., Awaitable[User]]:
    """Dependency: permission check first (so a 403 costs nothing), then one token."""

    async def dependency(user: User = Depends(require_permission(permission))) -> User:
        _enforce(user)
        return user

    return dependency


# --- Status endpoint -------------------------------------------------------

router = APIRouter(prefix="/auth", tags=["auth"])


class RateLimitStatus(BaseModel):
    remaining: int
    capacity: int
    refill_per_minute: float


@router.get("/rate-limit", response_model=RateLimitStatus)
async def rate_limit_status(user: User = Depends(current_user)) -> RateLimitStatus:
    """The caller's bucket. Reading it does not consume a token."""
    return RateLimitStatus(
        remaining=int(limiter.remaining(user.email)),
        capacity=int(limiter.capacity),
        refill_per_minute=RATE_LIMIT_REFILL_PER_MINUTE,
    )
