"""POST /chat: runs the agent graph and streams its progress as Server-Sent Events.

Event types (each `data:` is JSON):
    agent    {"agent", "status": start|progress|done|error, "detail", ...}  activity panel
    token    {"text"}                                                        answer, piece by piece
    sources  {"sources": [...]}                                              citations
    error    {"detail", "request_id"}                                        safe message, stream ends
    done     {"request_id"}                                                  always last

Errors after the stream has started can't change the HTTP status any more, so
they are sent as an `error` event with the same safe message and request id the
JSON error responses use; details go to the log only.
"""
import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.agents.graph import get_graph
from app.auth import User
from app.errors import GENERIC_ERROR, AppError
from app.logging_config import request_id_var
from app.rate_limit import rate_limited
from app.rbac import Permission
from app.tracing import request_metadata

log = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message must not be blank")
        return v.strip()


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def chat_events(user: User, message: str) -> AsyncIterator[str]:
    request_id = request_id_var.get()
    trace = request_metadata(user)
    config = {"run_name": "chat", "metadata": trace["metadata"], "tags": trace["tags"]}
    state = {"question": message, "role": user.role.value}
    try:
        async for event in get_graph().astream(state, config=config, stream_mode="custom"):
            kind = event.pop("type")
            yield sse(kind, event)
    except AppError as exc:
        log.error("chat_failed", extra={"error_type": type(exc).__name__,
                                        "error": exc.internal_detail[:300]})
        yield sse("error", {"detail": exc.public_message, "request_id": request_id})
    except Exception:
        log.exception("chat_failed")
        yield sse("error", {"detail": GENERIC_ERROR, "request_id": request_id})
    yield sse("done", {"request_id": request_id})


@router.post("/chat")
async def chat(body: ChatRequest, user: User = Depends(rate_limited(Permission.CHAT))) -> StreamingResponse:
    """Ask the assistant. Streams agent activity, the answer and its sources (SSE)."""
    log.info("chat_request", extra={"message_chars": len(body.message)})
    return StreamingResponse(
        chat_events(user, body.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
