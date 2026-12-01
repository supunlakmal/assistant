# MCP enterprise-data server. Build context: mcp_server/
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install --no-cache-dir --retries 10 --timeout 120 -r requirements.txt

COPY server.py tools.py data.json ./

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8100
CMD ["python", "server.py"]
