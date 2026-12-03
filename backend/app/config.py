"""Settings loaded from environment variables (and backend/.env in development)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

JWT_SECRET = os.getenv("JWT_SECRET")
if not JWT_SECRET:
    raise RuntimeError(
        "JWT_SECRET is not set. Copy backend/.env.example to backend/.env and fill it in."
    )
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

# Per-user token bucket: burst size, and long-run requests per minute.
RATE_LIMIT_CAPACITY = int(os.getenv("RATE_LIMIT_CAPACITY", "10"))
RATE_LIMIT_REFILL_PER_MINUTE = float(os.getenv("RATE_LIMIT_REFILL_PER_MINUTE", "6"))

# Logging: LOG_FORMAT is "json" (one JSON object per line) or "text" (readable).
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = os.getenv("LOG_FORMAT", "json")

# Knowledge-base documents (Markdown with a metadata header). Defaults to the
# repo's data/documents folder.
DOCUMENTS_DIR = Path(
    os.getenv("DOCUMENTS_DIR", Path(__file__).resolve().parents[2] / "data" / "documents")
)

# Vector store: PostgreSQL with the pgvector extension (docker compose service `db`).
# The defaults match docker-compose.yml for local development; set POSTGRES_PASSWORD
# to something else for any shared deployment. Nothing connects at import time, so
# the API and tests start without a database.
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "127.0.0.1")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "assistant")
POSTGRES_USER = os.getenv("POSTGRES_USER", "assistant")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "assistant")
POSTGRES_POOL_SIZE = int(os.getenv("POSTGRES_POOL_SIZE", "5"))
POSTGRES_CONNECT_TIMEOUT = float(os.getenv("POSTGRES_CONNECT_TIMEOUT", "5"))

# Embedding model, run locally by fastembed (downloaded once, then cached).
# Changing the model usually changes the dimension: then drop the `chunks` table
# and run scripts/ingest.py again.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))
EMBEDDING_CACHE_DIR = os.getenv("EMBEDDING_CACHE_DIR") or None

# Knowledge search: default balance between meaning and keywords (1 = meaning
# only, 0 = keywords only), how many candidates each side returns before they
# are merged, and the time budget for one search before it fails with a 503.
SEARCH_DEFAULT_ALPHA = float(os.getenv("SEARCH_DEFAULT_ALPHA", "0.7"))
SEARCH_CANDIDATES = int(os.getenv("SEARCH_CANDIDATES", "30"))
SEARCH_TIMEOUT_SECONDS = float(os.getenv("SEARCH_TIMEOUT_SECONDS", "10"))

# MCP enterprise-data server. The token is a shared secret with mcp_server/.env.
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8100/mcp")
MCP_API_TOKEN = os.getenv("MCP_API_TOKEN") or None
MCP_TIMEOUT_SECONDS = float(os.getenv("MCP_TIMEOUT_SECONDS", "10"))

# Python analysis tool (sandboxed pandas): time limit per run, parallel runs.
ANALYSIS_TIMEOUT_SECONDS = float(os.getenv("ANALYSIS_TIMEOUT_SECONDS", "5"))
ANALYSIS_MAX_CONCURRENT = int(os.getenv("ANALYSIS_MAX_CONCURRENT", "4"))

# LLM: Google Gemini. "main" model for research and answers, "fast" model for
# routing and sub-agents. RPM values pace calls below the free-tier limits.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or None
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
GEMINI_MODEL_RPM = float(os.getenv("GEMINI_MODEL_RPM", "5"))
GEMINI_FAST_MODEL_RPM = float(os.getenv("GEMINI_FAST_MODEL_RPM", "10"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
# A 429 asking to wait longer than this is treated as an exhausted (daily) quota.
LLM_MAX_RETRY_WAIT_SECONDS = float(os.getenv("LLM_MAX_RETRY_WAIT_SECONDS", "30"))
# How long a call may wait for its model's pacing slot before trying the fallback.
LLM_MAX_QUEUE_SECONDS = float(os.getenv("LLM_MAX_QUEUE_SECONDS", "30"))

# Conversation memory: SQLite checkpoint file, how many earlier messages go into
# prompts, and how many are stored per conversation.
MEMORY_DB_PATH = Path(os.getenv("MEMORY_DB_PATH", Path(__file__).resolve().parent.parent / "data" / "memory.db"))
CHAT_HISTORY_MESSAGES = int(os.getenv("CHAT_HISTORY_MESSAGES", "6"))
MEMORY_MAX_STORED_MESSAGES = int(os.getenv("MEMORY_MAX_STORED_MESSAGES", "20"))

# Research agent (RLM): max documents read per request, batch size per sub-agent
# (documents and characters), and how many notes one aggregation call merges.
RLM_MAX_DOCUMENTS = int(os.getenv("RLM_MAX_DOCUMENTS", "24"))
RLM_BATCH_DOCS = int(os.getenv("RLM_BATCH_DOCS", "4"))
RLM_BATCH_CHARS = int(os.getenv("RLM_BATCH_CHARS", "8000"))
RLM_FAN_IN = int(os.getenv("RLM_FAN_IN", "6"))
