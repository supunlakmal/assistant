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
