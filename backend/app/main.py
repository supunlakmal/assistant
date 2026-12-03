from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config, vector_store
from app.agents.graph import use_checkpointer
from app.analytics import router as analytics_router
from app.auth import router as auth_router
from app.chat import router as chat_router
from app.config import LOG_FORMAT, LOG_LEVEL
from app.errors import register_exception_handlers
from app.feedback import router as feedback_router
from app.logging_config import setup_logging
from app.mcp_client import router as mcp_router
from app.middleware import RequestContextMiddleware
from app.rate_limit import router as rate_limit_router
from app.screens import router as screens_router
from app.search import router as search_router

setup_logging(LOG_LEVEL, LOG_FORMAT)



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open the SQLite conversation memory for the lifetime of the server; close the
    vector-store connection pool (opened on the first search) on shutdown."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    config.MEMORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(config.MEMORY_DB_PATH)) as saver:
        use_checkpointer(saver)
        try:
            yield
        finally:
            vector_store.close_pool()


app = FastAPI(title="Assistant API", lifespan=lifespan)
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
app.include_router(feedback_router)  # before chat: /chat/feedback
app.include_router(chat_router)
app.include_router(search_router)
app.include_router(mcp_router)
app.include_router(analytics_router)
app.include_router(screens_router)
app.include_router(rate_limit_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
