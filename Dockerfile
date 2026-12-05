FROM python:3.13.5-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-person3.txt .
COPY models/esci-relevance-ranker-v1.0.0/requirements.txt models/esci-relevance-ranker-v1.0.0/
RUN pip install --no-cache-dir -r requirements-person3.txt

COPY models/ models/
COPY artifacts/person3_handoff.json artifacts/
COPY src/ src/
COPY tests/ tests/
COPY config/ config/

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
