"""Per-request context: request id, one access-log line, last-resort 500 handling.

Written as plain ASGI middleware rather than Starlette's BaseHTTPMiddleware,
which runs the app in a separate task and buffers streaming responses (SSE).

Design patterns:
- Middleware (chain of responsibility): every request passes through here
  before and after the route, for the request id, logging and 500 handling.
"""
import logging
import re
import time
import uuid

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import GENERIC_ERROR, error_body
from app.logging_config import request_id_var, user_var

log = logging.getLogger("app.request")

# Accept a caller's X-Request-ID only if it is short and plain, so it can't be
# used to inject fake lines or huge values into the logs.
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _VALID_REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex[:16]
        # Each request runs in its own asyncio task with a copied context, so
        # these values can't leak into other requests.
        request_id_var.set(request_id)
        user_var.set("-")

        status = 500
        response_started = False
        started_at = time.perf_counter()

        async def send_with_request_id(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-request-id", request_id.encode()),
                ]
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            log.exception("unhandled_error")
            if response_started:  # mid-stream: too late to send an error response
                raise
            status = 500
            response = JSONResponse(
                error_body(GENERIC_ERROR), 500, headers={"X-Request-ID": request_id}
            )
            await response(scope, receive, send)
        finally:
            log.log(
                logging.ERROR if status >= 500 else logging.INFO,
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started_at) * 1000, 1),
                },
            )
