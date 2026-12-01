# syntax=docker/dockerfile:1
# Streamlit chat UI. Build context: frontend/
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
# pip cache kept between builds; retried because a slow connection can cut a download short
RUN --mount=type=cache,target=/root/.cache/pip \
    for i in 1 2 3; do pip install --retries 10 --timeout 120 -r requirements.txt && exit 0; sleep 5; done; exit 1

COPY app.py api.py ./
COPY views ./views

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
