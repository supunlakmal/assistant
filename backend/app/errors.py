"""Error types and handlers that give every error the same safe JSON shape.

Every error response body is:
    {"detail": <user-facing message>, "request_id": <id that matches the logs>}

Internal details (exception text, stack traces, upstream error bodies) go to
the log only, never to the client, so nothing about the system leaks into
an answer shown under the bank's brand.
"""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.logging_config import request_id_var

log = logging.getLogger(__name__)

GENERIC_ERROR = (
    "Something went wrong on our side. Please try again, and quote the "
    "reference if it keeps happening."
)


class AppError(Exception):
    """Base for expected failures of a dependency (LLM, vector DB, MCP, tools).

    `public_message` is safe to show users; `internal_detail` is logged only.
    """

    status_code = 500
    public_message = GENERIC_ERROR

    def __init__(self, internal_detail: str = "", public_message: str | None = None) -> None:
        super().__init__(internal_detail or self.public_message)
        self.internal_detail = internal_detail
        if public_message:
            self.public_message = public_message


class LLMUnavailableError(AppError):
    status_code = 503
    public_message = "The assistant is temporarily unavailable. Please try again shortly."


class VectorStoreUnavailableError(AppError):
    status_code = 503
    public_message = "Document search is temporarily unavailable. Please try again shortly."


class MCPUnavailableError(AppError):
    status_code = 502
    public_message = "Enterprise data services are temporarily unavailable."


class ToolTimeoutError(AppError):
    status_code = 504
    public_message = "A tool took too long to respond. Please try again."


def error_body(detail: object, **extra: object) -> dict:
    return {"detail": detail, **extra, "request_id": request_id_var.get()}


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(error_body(exc.detail), exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {
                "field": ".".join(str(p) for p in e["loc"] if p != "body") or "body",
                "message": e["msg"],
            }
            for e in exc.errors()
        ]
        log.warning("invalid_request", extra={"errors": errors})
        return JSONResponse(error_body("Invalid request.", errors=errors), 422)

    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError) -> JSONResponse:
        log.error(
            "dependency_failure",
            extra={"error_type": type(exc).__name__, "internal_detail": exc.internal_detail},
        )
        return JSONResponse(error_body(exc.public_message), exc.status_code)

    # Unhandled exceptions are caught in RequestContextMiddleware, which can
    # still attach the request id header to the 500 response.
