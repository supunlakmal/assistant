import asyncio
from collections.abc import AsyncIterator

import uvicorn
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.auth import User
from app.analytics import router as analytics_router
from app.auth import router as auth_router
from app.config import LOG_FORMAT, LOG_LEVEL
from app.errors import register_exception_handlers
from app.logging_config import setup_logging
from app.middleware import RequestContextMiddleware
from app.rate_limit import rate_limited
from app.rate_limit import router as rate_limit_router
from app.rbac import Permission
from app.screens import router as screens_router
from app.mcp_client import router as mcp_router
from app.search import router as search_router

setup_logging(LOG_LEVEL, LOG_FORMAT)

app = FastAPI(title="Assistant API")
register_exception_handlers(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],  # Streamlit default
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)
# Added last, so it is the outermost middleware and wraps everything else.
app.add_middleware(RequestContextMiddleware)
app.include_router(auth_router)
app.include_router(search_router)
app.include_router(mcp_router)
app.include_router(analytics_router)
app.include_router(screens_router)
app.include_router(rate_limit_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def _demo_events() -> AsyncIterator[str]:
    for i in range(1, 6):
        yield f"data: tick {i}\n\n"
        await asyncio.sleep(0.5)
    yield "event: done\ndata: [DONE]\n\n"


@app.get("/stream")
async def stream(
    user: User = Depends(rate_limited(Permission.CHAT)),
) -> StreamingResponse:
    """Demo SSE endpoint; replace with the real chat stream later."""
    return StreamingResponse(
        _demo_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
