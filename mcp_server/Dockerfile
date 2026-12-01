# syntax=docker/dockerfile:1
# MCP enterprise-data server. Build context: mcp_server/
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
# pip cache kept between builds; retried because a slow connection can cut a download short
RUN --mount=type=cache,target=/root/.cache/pip \
    for i in 1 2 3; do pip install --retries 10 --timeout 120 -r requirements.txt && exit 0; sleep 5; done; exit 1

COPY server.py tools.py data.json ./

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8100
CMD ["python", "server.py"]
