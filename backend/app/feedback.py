"""Answer feedback (👍/👎) -> LangSmith, the feedback loop for answer quality.

Each chat turn runs under a known LangSmith run id (`chat.chat_events` sets it). The
`done` event gives the client that id plus a feedback token: an HMAC of the user and
the run id, signed with JWT_SECRET. `POST /chat/feedback` accepts a score only with a
valid token, so a user can rate their own answers and nobody else's, without the
server storing anything.

The rating is attached to the chat's trace as feedback `user_score` (1 = 👍, 0 = 👎)
with an optional comment, so in LangSmith you can filter the 👎 answers and open
their traces to see why (route, retrieved passages, tool calls). Re-rating the same
answer updates the earlier score instead of adding another one.

Design patterns:
- Feedback loop: user ratings are attached to traces to improve answer quality.
- Cached singleton: `@lru_cache(maxsize=1)` creates the LangSmith client once.
- Signed token (HMAC): stateless proof that the answer belongs to the user.
"""
import asyncio
import hashlib
import hmac
import logging
import os
import uuid
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app import config as app_config
from app import tracing
from app.auth import User
from app.errors import AppError
from app.rate_limit import rate_limited
from app.rbac import Permission

log = logging.getLogger(__name__)

FEEDBACK_KEY = "user_score"
FEEDBACK_TIMEOUT_SECONDS = 10


class FeedbackUnavailableError(AppError):
    status_code = 503
    public_message = "Feedback couldn't be saved right now. Please try again later."


class InvalidFeedbackTokenError(AppError):
    status_code = 403
    public_message = "This answer can't be rated from your account."


def feedback_token(user: User, run_id: str) -> str:
    message = f"feedback:{user.email.lower()}:{run_id}".encode()
    return hmac.new(app_config.JWT_SECRET.encode(), message, hashlib.sha256).hexdigest()


def feedback_id(user: User, run_id: str) -> uuid.UUID:
    """Same id for the same user and answer, so a second vote updates the first."""
    return uuid.uuid5(uuid.NAMESPACE_URL, feedback_token(user, run_id))


@lru_cache(maxsize=1)
def _client():
    from langsmith import Client  # reads LANGSMITH_* from the environment
    return Client()


@lru_cache(maxsize=1)
def _project_id():
    """The LangSmith project the chat traces go to (feedback is stored with it)."""
    return _client().read_project(project_name=os.getenv("LANGSMITH_PROJECT", "default")).id


def _send(run_id: str, fid: uuid.UUID, score: int, comment: str | None) -> None:
    from langsmith.utils import LangSmithConflictError
    client = _client()
    try:
        client.create_feedback(run_id, FEEDBACK_KEY, score=score, comment=comment, feedback_id=fid,
                               session_id=_project_id(), stop_after_attempt=2)
    except LangSmithConflictError:  # already rated: change the vote
        client.update_feedback(fid, score=score, comment=comment)


class FeedbackRequest(BaseModel):
    run_id: uuid.UUID
    feedback_token: str = Field(min_length=64, max_length=64)
    score: Literal[0, 1] = Field(description="1 = helpful (👍), 0 = not helpful (👎)")
    comment: str | None = Field(default=None, max_length=1000)


router = APIRouter(tags=["chat"])


@router.post("/chat/feedback", status_code=202)
async def submit_feedback(body: FeedbackRequest,
                          user: User = Depends(rate_limited(Permission.CHAT))) -> dict:
    """Rate an answer. `run_id` and `feedback_token` come from the chat's `done` event."""
    run_id = str(body.run_id)
    if not hmac.compare_digest(body.feedback_token, feedback_token(user, run_id)):
        raise InvalidFeedbackTokenError("feedback token does not match user and run")
    if not tracing.enabled():
        raise FeedbackUnavailableError("LangSmith tracing is disabled",
                                       public_message="Feedback needs LangSmith tracing, which is turned off.")
    comment = tracing.redact_text(body.comment.strip()) if body.comment and body.comment.strip() else None
    try:
        await asyncio.wait_for(
            asyncio.to_thread(_send, run_id, feedback_id(user, run_id), body.score, comment),
            FEEDBACK_TIMEOUT_SECONDS)
    except Exception as exc:  # LangSmith down, slow or rejecting: the chat itself is unaffected
        raise FeedbackUnavailableError(f"LangSmith feedback failed: {exc!r}"[:300]) from None
    log.info("feedback_received", extra={"score": body.score, "has_comment": comment is not None,
                                         "run_id": run_id, "role": user.role.value})
    return {"status": "recorded", "score": body.score}
