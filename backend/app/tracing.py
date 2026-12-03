"""LangSmith tracing helpers.

Configuration is read by the langsmith SDK from the environment (loaded from
backend/.env by app.config): LANGSMITH_TRACING, LANGSMITH_API_KEY,
LANGSMITH_PROJECT, LANGSMITH_WORKSPACE_ID, LANGSMITH_ENDPOINT.

How it is used:
- Functions are wrapped with `langsmith.traceable`. Nested calls (also across
  `asyncio.to_thread` and `asyncio.gather`, which copy contextvars) become child
  runs, so one API request is one trace: e.g. knowledge_search -> embed ->
  pgvector_meaning_search + postgres_keyword_search. The LangGraph agents will nest under the same traces.
- Each top-level trace gets `request_metadata(user)`: the request id (same as
  the X-Request-ID header, the `ref:` shown in the UI and the logs) and the
  user's role. The email is not sent; the role is what matters for debugging RBAC.
- `redact` runs on traced inputs/outputs: card-like numbers and email addresses
  are masked, and long strings are truncated, so customer data and large
  payloads stay out of LangSmith.
- Tracing never breaks a request: the SDK sends in a background thread and only
  logs a warning if LangSmith is unreachable or the key is wrong.
"""
import os
import re
from typing import Any

from app.logging_config import request_id_var

MAX_TRACE_STRING = 2_000

_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def enabled() -> bool:
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


def redact_text(text: str) -> str:
    text = _CARD.sub("[CARD]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    if len(text) > MAX_TRACE_STRING:
        text = text[:MAX_TRACE_STRING] + f"... [{len(text) - MAX_TRACE_STRING} more chars]"
    return text


def redact(value: Any) -> Any:
    """Recursively mask and truncate strings in a traced payload."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if hasattr(value, "model_dump"):  # pydantic models
        return redact(value.model_dump())
    return value


def request_metadata(user, **extra: Any) -> dict[str, Any]:
    """`langsmith_extra` for a top-level traced call made on behalf of `user`."""
    role = getattr(user.role, "value", user.role)
    return {
        "metadata": {"request_id": request_id_var.get(), "user_role": role, **extra},
        "tags": [f"role:{role}"],
    }


def without(*names: str):
    """process_inputs that drops non-serialisable or huge arguments (clients, vectors)
    and redacts the rest."""
    def process(inputs: dict) -> dict:
        return redact({k: v for k, v in inputs.items() if k not in names})
    return process
