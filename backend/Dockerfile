# syntax=docker/dockerfile:1
# FastAPI backend + LangGraph agents. Build context: the repository root, because
# the knowledge-base documents in data/ are needed at runtime (research agent,
# analysis datasets). Layout in the image mirrors the repo, so config defaults work:
#   /app/backend   code      /app/data/documents   documents
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app/backend

# Dependencies first, so code changes don't reinstall them.
COPY backend/requirements.txt .
# pip cache kept between builds; retried because a slow connection can cut a download short
RUN --mount=type=cache,target=/root/.cache/pip \
    for i in 1 2 3; do pip install --retries 10 --timeout 120 -r requirements.txt && exit 0; sleep 5; done; exit 1

# The embedding model is downloaded at build time, so the container works offline
# and starts fast. Readable by the non-root user below.
ENV EMBEDDING_CACHE_DIR=/app/models
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/models')"

COPY data/documents /app/data/documents
COPY backend/app ./app
COPY backend/scripts ./scripts

# Non-root user; the data folder holds the conversation memory (SQLite) and is a volume.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/backend/data && chown appuser /app/backend/data
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
# Load the documents into the database on the first start (skipped once it has rows),
# then serve the API.
CMD ["sh", "-c", "python scripts/ingest.py --if-empty && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
