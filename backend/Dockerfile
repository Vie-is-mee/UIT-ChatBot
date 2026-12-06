FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WEB_SEARCH_ENABLED=false \
    OPENROUTER_REQUIRE_FREE_ONLY=true \
    RUNTIME_PROFILE=extractive_demo \
    V2_DATA_DIR=/app/data/v2 \
    V2_RUNTIME_DIR=/app/data/v2/runtime

WORKDIR /app

# Create unprivileged runtime user (UID 10001)
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

COPY backend/requirements-core.txt /app/backend/requirements-core.txt
RUN pip install --no-cache-dir -r /app/backend/requirements-core.txt

# Copy application code & configs (feedback/ and .env strictly excluded via .dockerignore)
COPY backend/app /app/backend/app
COPY backend/data/raw /app/backend/data/raw
COPY backend/docker-entrypoint.sh /app/backend/docker-entrypoint.sh
COPY uit_rag /app/uit_rag
COPY configs /app/configs
COPY benchmarks/uit_rag_bench /app/benchmarks/uit_rag_bench

ENV PYTHONPATH=/app:/app/backend

# Normalize line endings & grant minimal ownership to appuser
RUN sed -i 's/\r$//' /app/backend/docker-entrypoint.sh \
    && chmod 0555 /app/backend/docker-entrypoint.sh \
    && mkdir -p /app/data/v2/runtime \
    && chown -R appuser:appgroup /app/data

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3)"

ENTRYPOINT ["/app/backend/docker-entrypoint.sh"]
