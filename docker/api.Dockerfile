# RetainRight scoring API (Module 4). Build from repo root:
#   docker build -f docker/api.Dockerfile -t retainright-api .
#   docker run -p 8000:8000 retainright-api   ->  http://localhost:8000/docs
FROM python:3.11-slim
LABEL org.opencontainers.image.source="https://github.com/megrahhm-png/retainright-churn-analytics"
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
COPY configs/ configs/
COPY models/retainright_churn_model.joblib models/
RUN useradd --create-home scorer && mkdir -p logs && chown scorer logs
USER scorer
ENV RR_AUDIT_LOG=logs/privacy_audit.jsonl RR_EXPLANATION_DB=logs/explanation_store.db RR_ACTOR=scoring_api PORT=8000
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:${PORT}/health')"
# One worker: the model and SHAP explainer need about 400 MB, and the host may set its own PORT
CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT}"]
