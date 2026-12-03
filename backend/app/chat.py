"""POST /chat: runs the agent graph and streams its progress as Server-Sent Events.

Event types (each `data:` is JSON):
    agent    {"agent", "status": start|progress|done|error, "detail", ...}  activity panel
    token    {"text"}                                                        answer, piece by piece
    sources  {"sources": [...]}                                              citations
    error    {"detail", "request_id"}                                        safe message, stream ends
    done     {"request_id", "conversation_id", "run_id"?, "feedback_token"?} always last
             (run_id + feedback_token when tracing is on: rate the answer, app/feedback.py)

Errors after the stream has started can't change the HTTP status any more, so
they are sent as an `error` event with the same safe message and request id the
JSON error responses use; details go to the log only.

Conversation memory: the client sends a `conversation_id` (or gets a new one in
the `done` event). The checkpointer thread is `<user key>:<conversation_id>`,
where the user key is derived on the server from the authenticated user, so a
user can only ever reach their own conversations: the same id sent by someone
else points to a different, empty thread. The user key is a hash, so no email
address ends up in the checkpoint store or in LangSmith metadata.

Design patterns:
- Streaming: progress and answer tokens are sent as Server-Sent Events.
- Dependency injection: auth, RBAC and the rate limit are added by
  `Depends(rate_limited(Permission.CHAT))` on the route.
"""
import hashlib
import json
import logging
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Path
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, field_validator

from app import config as app_config
from app import tracing
from app.agents.graph import get_graph
from app.auth import User
from app.errors import GENERIC_ERROR, AppError
from app.feedback import feedback_token
from app.logging_config import request_id_var
from app.rate_limit import rate_limited
from app.rbac import Permission
from app.tracing import request_metadata

log = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

CONVERSATION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(
        default=None, pattern=CONVERSATION_ID_PATTERN,
        description="Continue this conversation; omit to start a new one",
    )

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message must not be blank")
        return v.strip()


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def thread_id(user: User, conversation_id: str) -> str:
    """Checkpointer key, scoped to the user (see module docstring)."""
    user_key = hashlib.sha256(f"{app_config.JWT_SECRET}:{user.email}".encode()).hexdigest()[:16]
    return f"{user_key}:{conversation_id}"


def turn_input(user: User, message: str) -> dict:
    """State for a new turn. Everything except the conversation is reset, so a
    previous turn's route, queries or sources never carry over."""
    return {
        "question": message,
        "role": user.role.value,
        # Explicit id, so the input guard can replace it with the sanitised text.
        "messages": [HumanMessage(message, id=uuid.uuid4().hex)],
        "blocked": False,
        "route": "retrieve",
        "route_reason": "",
        "standalone_question": "",
        "queries": [],
        "sources": [],
        "retrieval_error": None,
        "research_notes": "",
        "tool_results": [],
        "also_search": False,
        "answer": "",
    }


async def chat_events(user: User, message: str, conversation_id: str) -> AsyncIterator[str]:
    request_id = request_id_var.get()
    trace = request_metadata(user, conversation_id=conversation_id)
    run_id = str(uuid.uuid4())  # the LangSmith run id of this turn, for answer feedback
    config = {
        "run_name": "chat",
        "run_id": run_id,
        "metadata": trace["metadata"],  # conversation_id groups the turns into a LangSmith thread
        "tags": trace["tags"],
        "configurable": {"thread_id": thread_id(user, conversation_id)},
    }
    try:
        async for event in get_graph().astream(turn_input(user, message), config=config, stream_mode="custom"):
            kind = event.pop("type")
            yield sse(kind, event)
    except AppError as exc:
        log.error("chat_failed", extra={"error_type": type(exc).__name__,
                                        "error": exc.internal_detail[:300]})
        yield sse("error", {"detail": exc.public_message, "request_id": request_id})
    except Exception:
        log.exception("chat_failed")
        yield sse("error", {"detail": GENERIC_ERROR, "request_id": request_id})
    done = {"request_id": request_id, "conversation_id": conversation_id}
    if tracing.enabled():  # feedback is stored on the LangSmith trace
        done |= {"run_id": run_id, "feedback_token": feedback_token(user, run_id)}
    yield sse("done", done)


@router.post("/chat")
async def chat(body: ChatRequest, user: User = Depends(rate_limited(Permission.CHAT))) -> StreamingResponse:
    """Ask the assistant. Streams agent activity, the answer and its sources (SSE).
    Send the `conversation_id` from the `done` event to continue the conversation."""
    conversation_id = body.conversation_id or uuid.uuid4().hex
    log.info("chat_request", extra={"message_chars": len(body.message),
                                    "conversation_id": conversation_id,
                                    "new_conversation": body.conversation_id is None})
    return StreamingResponse(
        chat_events(user, body.message, conversation_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/chat/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str = Path(pattern=CONVERSATION_ID_PATTERN),
    user: User = Depends(rate_limited(Permission.CHAT)),
) -> None:
    """Delete a conversation's memory. Only affects the caller's own conversation."""
    await get_graph().checkpointer.adelete_thread(thread_id(user, conversation_id))
    log.info("conversation_deleted", extra={"conversation_id": conversation_id})
