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

# Pinecone vector store. The key is optional at import time so the API and tests
# run without it; code that needs Pinecone raises a clear error instead.
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY") or None
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "bank-knowledge")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
PINECONE_DENSE_MODEL = os.getenv("PINECONE_DENSE_MODEL", "llama-text-embed-v2")
PINECONE_SPARSE_MODEL = os.getenv("PINECONE_SPARSE_MODEL", "pinecone-sparse-english-v0")
PINECONE_DENSE_DIMENSION = int(os.getenv("PINECONE_DENSE_DIMENSION", "1024"))

# Knowledge search: default dense/sparse balance (1 = meaning only, 0 = keywords
# only) and the time budget for one search before it fails with a 503.
SEARCH_DEFAULT_ALPHA = float(os.getenv("SEARCH_DEFAULT_ALPHA", "0.7"))
SEARCH_TIMEOUT_SECONDS = float(os.getenv("SEARCH_TIMEOUT_SECONDS", "10"))

# MCP enterprise-data server. The token is a shared secret with mcp_server/.env.
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8100/mcp")
MCP_API_TOKEN = os.getenv("MCP_API_TOKEN") or None
MCP_TIMEOUT_SECONDS = float(os.getenv("MCP_TIMEOUT_SECONDS", "10"))

# Python analysis tool (sandboxed pandas): time limit per run, parallel runs.
ANALYSIS_TIMEOUT_SECONDS = float(os.getenv("ANALYSIS_TIMEOUT_SECONDS", "5"))
ANALYSIS_MAX_CONCURRENT = int(os.getenv("ANALYSIS_MAX_CONCURRENT", "4"))
