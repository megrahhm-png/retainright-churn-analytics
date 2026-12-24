# RetainRight data pipeline container (Module 3). The API image lives in docker/api.Dockerfile.
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PREFECT_HOME=/app/.prefect \
    RR_AUDIT_LOG=/app/logs/privacy_audit.jsonl

WORKDIR /app

# 1. Pinned dependencies first so Docker caches this layer between code changes
COPY requirements-pipeline.txt .
RUN pip install --no-cache-dir -r requirements-pipeline.txt

# 2. Pipeline code, configuration and tests (no data is ever baked into the image)
COPY configs/ configs/
COPY src/ src/
COPY pipeline/ pipeline/
COPY tests/ tests/
COPY dashboards/streamlit/assets/ dashboards/streamlit/assets/
COPY dashboards/monitoring/ dashboards/monitoring/
COPY pyproject.toml .gitignore ./

# 3. Least privilege: run as a non-root user that owns only the mounted working folders
RUN useradd --create-home --uid 10001 pipeline \
 && mkdir -p data/raw data/interim data/processed data/restricted reports logs gx_project .prefect \
 && chown -R pipeline:pipeline /app
USER pipeline

# Unit tests run at build time; a failing test fails the build
RUN RR_HASH_SALT=build-test-salt python -m pytest

# RR_HASH_SALT must be supplied at run time (docker run --env-file .env), never in the image
VOLUME ["/app/data", "/app/reports", "/app/logs", "/app/gx_project"]
ENTRYPOINT ["python", "-m", "pipeline.retainright_flow"]
